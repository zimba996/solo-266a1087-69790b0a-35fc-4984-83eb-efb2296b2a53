"""MoE 试跑台自动化测试：路由口径、放置约束、调度一致性、暂停恢复、HTTP API。

运行：
    /tmp/moevenv/bin/python -m unittest discover -s tests -v
或在装好依赖的环境中：
    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import moe_engine as M  # noqa: E402


SKEWED = M.build_samples()["skewed"]["features"]
BALANCED = M.build_samples()["balanced"]["features"]
MINI = M.build_samples()["mini"]["features"]


class TestGateRouting(unittest.TestCase):
    def test_route_shape_weights_and_top2(self):
        x = np.asarray(SKEWED, dtype=np.float64)
        w, b = M.make_gate()
        logits, top2, weights = M.gate_route(x, w, b)
        self.assertEqual(logits.shape, (24, 4))
        self.assertEqual(top2.shape, (24, 2))
        self.assertEqual(weights.shape, (24, 2))
        self.assertTrue(np.all(top2[:, 0] != top2[:, 1]))
        self.assertTrue(np.allclose(weights.sum(axis=1), 1.0, atol=1e-12))
        self.assertTrue(np.all(weights >= 0.0))
        for i in range(24):
            expected = set(np.argsort(-logits[i], kind="stable")[:2].tolist())
            self.assertEqual(set(top2[i].tolist()), expected)
            # rank0 必须是 logit 最大的专家
            self.assertEqual(int(top2[i, 0]), int(np.argmax(logits[i])))

    def test_skewed_sample_is_actually_skewed(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4)
        self.assertGreaterEqual(eng.top1_counts[0], 15)  # 24 中至少 15 个 top1 是 E0
        self.assertEqual(int(np.argmax(eng.load)), 0)    # pair 负载最热也是 E0


class TestPlacement(unittest.TestCase):
    def test_hard_constraints_for_all_budgets_and_caps(self):
        base = M.MoEEngine(SKEWED, [4, 4, 4], 4)
        for caps in ([4, 4, 4], [1, 1, 1], [12, 3, 7], [24, 1, 24], [2, 24, 1]):
            load = M.MoEEngine(SKEWED, caps, 4).load
            for total in M.COPY_BUDGETS:
                copies = M.plan_placement(load, caps, total)
                self.assertEqual(len(copies), total)
                self.assertEqual(sorted(c["copy_id"] for c in copies), list(range(total)))
                # 四个专家各至少一份
                self.assertEqual({c["expert"] for c in copies}, set(range(4)))
                per_card = {c: [] for c in range(3)}
                for cp in copies:
                    self.assertIn(cp["card"], (0, 1, 2))
                    per_card[cp["card"]].append(cp["expert"])
                for c, experts in per_card.items():
                    self.assertLessEqual(len(experts), 2, f"卡 {c} 超过 2 份")
                    self.assertEqual(len(experts), len(set(experts)), f"卡 {c} 同专家重复驻留")

    def test_placement_deterministic(self):
        load = [20, 8, 4, 16]
        a = M.plan_placement(load, [4, 4, 4], 6)
        b = M.plan_placement(load, [4, 4, 4], 6)
        self.assertEqual(a, b)

    def test_optimizer_beats_naive_base_layout(self):
        """枚举择优的代理瓶颈不应差于“每专家一份、平均撒”的朴素方案。"""
        load = [20, 8, 4, 16]
        caps = [4, 4, 4]
        chosen = M.plan_placement(load, caps, 5)
        ce_chosen = {c: sorted(cp["expert"] for cp in chosen if cp["card"] == c) for c in range(3)}
        proxy_chosen = M._placement_proxy(
            tuple(tuple(ce_chosen[c]) for c in range(3)), load, caps
        )[0]
        naive = ((0,), (1,), (2, 3))  # 朴素：卡0=E0, 卡1=E1, 卡2=E2+E3
        proxy_naive = M._placement_proxy(naive, load, caps)[0]
        self.assertLessEqual(proxy_chosen, proxy_naive)

    def test_more_copies_non_increasing_rounds_default_skewed(self):
        """回归守护：默认倾斜配置下 4→5→6 份的实际完成轮数单调不增。"""
        table = M.evaluate_copy_budgets(SKEWED, [4, 4, 4])
        rounds = [row["rounds"] for row in table]  # C=4,5,6
        self.assertEqual(rounds, sorted(rounds, reverse=True))  # 份数越多轮数单调不增
        self.assertEqual(rounds, [5, 4, 4])


class TestEquivalenceAndIntegrity(unittest.TestCase):
    def test_distributed_matches_reference_all_configs(self):
        for sid, x in (("skewed", SKEWED), ("balanced", BALANCED), ("mini", MINI)):
            for caps in ([4, 4, 4], [3, 5, 2], [8, 6, 6], [1, 1, 1]):
                for total in (4, 5, 6):
                    with self.subTest(sample=sid, caps=caps, copies=total):
                        eng = M.MoEEngine(x, caps, total).run_all()
                        self.assertTrue(eng.done)
                        self.assertTrue(eng.to_dict()["integrity"]["all_once"])
                        self.assertLess(eng.max_abs_diff(), 1e-10,
                                        msg=f"{sid} {caps} C={total} diff={eng.max_abs_diff()}")

    def test_arbitrary_user_features(self):
        rng = np.random.default_rng(20261205)
        x = rng.normal(0.0, 1.0, size=(12, M.D_MODEL)).tolist()
        for total in (4, 5, 6):
            eng = M.MoEEngine(x, [5, 3, 7], total).run_all()
            self.assertLess(eng.max_abs_diff(), 1e-10)
            self.assertEqual(len(set(eng.executed_ids)), eng.total_tasks)

    def test_outputs_are_finite_and_shapes(self):
        eng = M.MoEEngine(SKEWED, [4, 4, 4], 4).run_all()
        self.assertEqual(eng.y.shape, (24, 8))
        self.assertTrue(np.isfinite(eng.y).all())


class TestPauseResume(unittest.TestCase):
    def test_pause_hot_card_round_then_resume(self):
        x = SKEWED
        caps = [4, 4, 4]
        base = M.MoEEngine(x, caps, 4).run_all()
        self.assertEqual(base.round_no, 5)

        eng = M.MoEEngine(x, caps, 4)
        hot = int(np.argmax(eng.load))
        paused_card = next(c for c in range(3) if hot in eng.card_experts[c])
        self.assertEqual(paused_card, 0)  # 固定规划下最热 E0 独占卡 0

        r1 = eng.step(paused_card=paused_card)
        self.assertEqual(r1["round"], 1)
        self.assertEqual(r1["paused_card"], 0)
        self.assertEqual(r1["cards"][0]["processed"], 0)
        self.assertTrue(r1["cards"][0]["paused"])
        self.assertEqual(r1["cards"][0]["tasks"], [])
        # 其余两张卡本轮照常派发
        self.assertGreater(r1["cards"][1]["processed"], 0)
        self.assertGreater(r1["cards"][2]["processed"], 0)
        # 暂停卡队列任务原样保留（20 个 E0 任务）
        self.assertEqual(eng.queue_lengths()[0], eng.load[hot])
        # 已执行 id 无重复
        self.assertEqual(len(eng.executed_ids), len(set(eng.executed_ids)))

        # 恢复：再推进两轮（不暂停），确认只处理剩余任务
        eng.step()
        eng.step()
        counts_after_3 = [[c["processed"] for c in rr["cards"]] for rr in eng.rounds]
        self.assertEqual(counts_after_3[0], [0, 4, 4])
        self.assertEqual(counts_after_3[1], [4, 4, 4])
        self.assertEqual(counts_after_3[2], [4, 4, 4])

        eng.run_all()
        self.assertTrue(eng.done)
        # 暂停损失的一轮由热卡串行承担 -> 总轮数恰好 +1
        self.assertEqual(eng.round_no, base.round_no + 1)
        self.assertLess(eng.final_diff, 1e-10)
        ig = eng.to_dict()["integrity"]
        self.assertTrue(ig["all_once"])
        self.assertEqual(ig["executed"], 48)
        # 每张卡的累计处理量与无暂停基线一致（暂停只改变轮次节奏，不改变分工总量）
        self.assertEqual(eng.card_totals, base.card_totals)

    def test_pause_each_card_on_mini(self):
        for pc in range(3):
            eng = M.MoEEngine(MINI, [3, 3, 3], 4)
            r = eng.step(paused_card=pc)
            self.assertEqual(r["cards"][pc]["processed"], 0)
            eng.run_all()
            self.assertLess(eng.final_diff, 1e-10)
            self.assertTrue(eng.to_dict()["integrity"]["all_once"])

    def test_step_after_finish_raises(self):
        eng = M.MoEEngine(MINI, [3, 3, 3], 4).run_all()
        with self.assertRaises(M.EngineFinished):
            eng.step()

    def test_invalid_configs_rejected(self):
        with self.assertRaises(M.ConfigError):
            M.MoEEngine([[1.0] * 7], [4, 4, 4], 4)          # 维度错
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4], 4)                  # 卡数错
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [4, 4, 4], 7)               # 份数超范围
        with self.assertRaises(M.ConfigError):
            M.MoEEngine(SKEWED, [0, 4, 4], 4)               # cap 下界
        with self.assertRaises(M.ConfigError):
            M.MoEEngine([[np.nan] + [0.0] * 7], [4, 4, 4], 4)  # NaN


class TestHTTPAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, ROOT)
        import app as flask_app  # noqa: E402
        cls.app = flask_app.app
        cls.client = cls.app.test_client()
        cls.flask_app = flask_app

    def _new_session(self, caps=(4, 4, 4), copies=4):
        meta = self.client.get("/api/meta").get_json()
        skewed = next(s for s in meta["samples"] if s["id"] == "skewed")
        r = self.client.post("/api/sessions", json={
            "features": skewed["features"], "pair_caps": list(caps), "total_copies": copies,
        })
        self.assertEqual(r.status_code, 200, r.data.decode())
        return r.get_json()["state"]

    def _step(self, sid, *, op_id=None, expected=None, pause=None, gen=None):
        body = {}
        if op_id is not None:
            body["op_id"] = op_id
        if expected is not None:
            body["expected_round"] = expected
        if pause is not None:
            body["pause_card"] = pause
        if gen is not None:
            body["generation"] = gen
        return self.client.post(f"/api/sessions/{sid}/step", json=body)

    def test_health_meta_page_static(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        meta = self.client.get("/api/meta").get_json()
        self.assertEqual(meta["n_experts"], 4)
        self.assertEqual(meta["n_cards"], 3)
        self.assertEqual(meta["copy_budgets"], [4, 5, 6])
        self.assertIn("skewed", {s["id"] for s in meta["samples"]})
        self.assertEqual(self.client.get("/").status_code, 200)
        js = self.client.get("/static/js/app.js")
        self.assertEqual(js.status_code, 200)
        js.close()
        css = self.client.get("/static/css/style.css")
        self.assertEqual(css.status_code, 200)
        css.close()

    def test_full_session_pause_run_verify_reset(self):
        meta = self.client.get("/api/meta").get_json()
        skewed = next(s for s in meta["samples"] if s["id"] == "skewed")
        r = self.client.post("/api/sessions", json={
            "features": skewed["features"], "pair_caps": [4, 4, 4], "total_copies": 4,
        })
        self.assertEqual(r.status_code, 200, r.data.decode())
        st = r.get_json()["state"]
        sid = st["session_id"]
        self.assertEqual(st["b"], 24)
        self.assertEqual(len(st["whatif"]), 3)
        self.assertFalse(st["done"])

        # 暂停卡 0 推进一轮
        r = self.client.post(f"/api/sessions/{sid}/step", json={"pause_card": 0})
        self.assertEqual(r.status_code, 200, r.data.decode())
        st = r.get_json()["state"]
        self.assertEqual(st["round_no"], 1)
        self.assertEqual(st["rounds"][-1]["cards"][0]["processed"], 0)

        # 正常推进两轮
        self.assertEqual(
            self.client.post(f"/api/sessions/{sid}/step", json={}).status_code, 200)
        self.assertEqual(
            self.client.post(f"/api/sessions/{sid}/step", json={"pause_card": None}).status_code, 200)

        # 运行到完成
        r = self.client.post(f"/api/sessions/{sid}/run")
        self.assertEqual(r.status_code, 200)
        st = r.get_json()["state"]
        self.assertTrue(st["done"])
        self.assertLess(st["final_diff"], 1e-9)
        self.assertTrue(st["integrity"]["all_once"])

        # 核对端点
        v = self.client.post(f"/api/sessions/{sid}/verify").get_json()
        self.assertTrue(v["matches"], v)
        self.assertLess(v["max_abs_diff"], 1e-9)

        # 状态读取
        self.assertEqual(self.client.get(f"/api/sessions/{sid}").status_code, 200)

        # 重置
        r = self.client.post(f"/api/sessions/{sid}/reset")
        st = r.get_json()["state"]
        self.assertEqual(st["round_no"], 0)
        self.assertFalse(st["done"])
        self.assertEqual(st["integrity"]["executed"], 0)

    def test_create_from_sample_id_and_error_paths(self):
        r = self.client.post("/api/sessions", json={"sample_id": "mini"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["state"]["b"], 8)

        r = self.client.post("/api/sessions", json={"features": [[1.0] * 7]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("维度", r.get_json()["error"])

        r = self.client.post("/api/sessions/nonexistent/step", json={})
        self.assertEqual(r.status_code, 404)

        sid = self.client.post("/api/sessions", json={"sample_id": "mini"}).get_json()["state"]["session_id"]
        self.client.post(f"/api/sessions/{sid}/run")
        r = self.client.post(f"/api/sessions/{sid}/step", json={})
        self.assertEqual(r.status_code, 409)


class TestIdempotentStep(unittest.TestCase):
    """丢响应重试、轮次冲突、重置后迟到请求、每轮入账一次。"""

    def setUp(self):
        import app as flask_app  # noqa: E402
        self.app = flask_app.app
        self.client = self.app.test_client()
        self.flask_app = flask_app

    def _sid(self, sample="mini", caps=(3, 3, 3), copies=4):
        st = self.client.post("/api/sessions", json={
            "sample_id": sample, "pair_caps": list(caps), "total_copies": copies,
        }).get_json()["state"]
        return st["session_id"], st

    def _step(self, sid, **body):
        return self.client.post(f"/api/sessions/{sid}/step", json=body)

    def test_retry_after_lost_response_executes_once(self):
        """同一 op_id 重发：第一次真正推进，第二次只重放，不会多跑一轮。"""
        sid, st = self._sid()
        gen = st["generation"]
        body = dict(op_id="op-lost-1", pause_card=0, expected_round=0, generation=gen)
        r1 = self._step(sid, **body)
        self.assertEqual(r1.status_code, 200, r1.data.decode())
        d1 = r1.get_json()
        self.assertEqual(d1["applied_round"], 1)
        self.assertFalse(d1["replayed"])
        self.assertEqual(d1["state"]["round_no"], 1)

        # 客户端没收到响应 -> 重试同一操作
        r2 = self._step(sid, **body)
        self.assertEqual(r2.status_code, 200, r2.data.decode())
        d2 = r2.get_json()
        self.assertTrue(d2["replayed"])
        self.assertEqual(d2["applied_round"], 1)
        self.assertEqual(d2["applied_pause_card"], 0)
        self.assertEqual(d2["state"]["round_no"], 1)  # 没有多跑一轮
        self.assertEqual(d2["state"]["rounds"][-1]["cards"][0]["processed"], 0)
        self.assertEqual(d2["state"]["integrity"]["executed"], len(d2["state"]["rounds"][-1]["cards"][0]["tasks"]) +
                         sum(len(c["tasks"]) for c in d2["state"]["rounds"][-1]["cards"][1:]))

    def test_retry_after_other_client_advanced(self):
        """原操作其实已执行（来自另一客户端），重试时确认并回报当时的轮次/暂停卡。"""
        sid, st = self._sid()
        gen = st["generation"]
        # 另一客户端的正常推进占了第 1 轮
        r_other = self._step(sid, pause_card=None, expected_round=0, generation=gen)
        self.assertEqual(r_other.status_code, 200)
        # 本客户端重试自己“暂停卡 1”的原操作：目标轮 1 已被占用 -> 冲突
        r = self._step(sid, op_id="op-mine-1", pause_card=1, expected_round=0, generation=gen)
        self.assertEqual(r.status_code, 409)
        d = r.get_json()
        self.assertEqual(d["code"], "conflict")
        self.assertEqual(d["target_round"], 1)
        self.assertEqual(d["state"]["round_no"], 1)

        # 同一 op_id 此前已在服务端执行过（相同操作出现在 ops 日志）：重放
        self.flask_app.SESSIONS[sid]["ops"]["op-prior"] = {
            "target_round": 1, "pause_card": 0, "round": 1, "generation": gen,
        }
        r2 = self._step(sid, op_id="op-prior", pause_card=0, expected_round=0, generation=gen)
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertTrue(d2["replayed"])
        self.assertEqual(d2["applied_round"], 1)
        self.assertEqual(d2["applied_pause_card"], 0)
        self.assertEqual(d2["state"]["round_no"], 1)

    def test_retry_confirms_original_after_later_rounds_by_other_client(self):
        """原操作已执行且其他客户端又推进了后续轮次：仍回报当时轮次并同步当前进度。"""
        sid, st = self._sid(sample="skewed", caps=(4, 4, 4))
        gen = st["generation"]
        body = {"op_id": "op-lost-then-advanced", "pause_card": 0,
                "expected_round": 0, "generation": gen}
        d1 = self._step(sid, **body).get_json()
        self.assertEqual(d1["applied_round"], 1)
        # 另一客户端随后又推进两轮
        for exp in (1, 2):
            r = self._step(sid, op_id=f"other-{exp}", expected_round=exp, generation=gen)
            self.assertEqual(r.status_code, 200)
        # 本客户端现在才重试旧操作
        d2 = self._step(sid, **body).get_json()
        self.assertTrue(d2["replayed"])
        self.assertEqual(d2["applied_round"], 1)
        self.assertEqual(d2["applied_pause_card"], 0)
        self.assertEqual(d2["state"]["round_no"], 3)  # 同步到当前进度
        self.assertEqual(d2["state"]["rounds"][0]["cards"][0]["processed"], 0)
        self.assertTrue(d2["state"]["integrity"]["no_duplicate"])

    def test_target_round_not_yet_run_is_applied_once(self):
        """原操作尚未执行（目标轮空闲）时补做一次，不是简单跳过。"""
        sid, st = self._sid(sample="skewed", caps=(4, 4, 4))
        gen = st["generation"]
        # 先正常推进一轮
        first = self._step(sid, pause_card=None, expected_round=0, generation=gen).get_json()
        self.assertEqual(first["state"]["round_no"], 1)
        # 客户端以为自己在第 1 轮发起了“暂停卡 0”，但请求迟到；目标轮 2 未被占用 -> 补做
        r = self._step(sid, op_id="op-late-2", pause_card=0, expected_round=1, generation=gen)
        self.assertEqual(r.status_code, 200, r.data.decode())
        d = r.get_json()
        self.assertFalse(d["replayed"])
        self.assertEqual(d["applied_round"], 2)
        self.assertEqual(d["state"]["rounds"][-1]["round"], 2)
        self.assertEqual(d["state"]["rounds"][-1]["cards"][0]["processed"], 0)
        # 再重试同一 op_id：不重复推进
        r2 = self._step(sid, op_id="op-late-2", pause_card=0, expected_round=1, generation=gen)
        d2 = r2.get_json()
        self.assertTrue(d2["replayed"])
        self.assertEqual(d2["state"]["round_no"], 2)

    def test_late_request_after_reset_is_rejected(self):
        """重置后到达的旧代次请求：失效并返回当前状态，不推进已清零的试跑。"""
        sid, st = self._sid()
        gen = st["generation"]
        reset = self.client.post(f"/api/sessions/{sid}/reset")
        self.assertEqual(reset.status_code, 200)
        st2 = reset.get_json()["state"]
        self.assertEqual(st2["generation"], gen + 1)
        self.assertEqual(st2["round_no"], 0)
        # 旧代次请求（假设它在重置前点击、重置后才到达）
        r = self._step(sid, op_id="op-before-reset", pause_card=2, expected_round=0, generation=gen)
        self.assertEqual(r.status_code, 409)
        d = r.get_json()
        self.assertEqual(d["code"], "reset")
        self.assertEqual(d["state"]["round_no"], 0)
        self.assertEqual(d["state"]["generation"], gen + 1)
        # 状态确实没有推进
        self.assertEqual(self.client.get(f"/api/sessions/{sid}").get_json()["state"]["round_no"], 0)
        # 新代次重试同一 op_id 正常执行
        r2 = self._step(sid, op_id="op-before-reset", pause_card=2, expected_round=0, generation=gen + 1)
        self.assertEqual(r2.status_code, 200, r2.data.decode())
        self.assertEqual(r2.get_json()["state"]["round_no"], 1)
        self.assertEqual(r2.get_json()["state"]["rounds"][-1]["cards"][2]["processed"], 0)

    def test_run_occupies_rounds_for_conflict_detection(self):
        sid, st = self._sid()
        gen = st["generation"]
        r = self.client.post(f"/api/sessions/{sid}/run", json={"generation": gen})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["state"]["done"])
        # 点击时在第 0 轮，目标轮 1 已被 run 执行 -> 冲突（而不是 200 多跑）
        r2 = self._step(sid, op_id="op-after-run", pause_card=0, expected_round=0, generation=gen)
        self.assertEqual(r2.status_code, 409)
        d = r2.get_json()
        self.assertEqual(d["code"], "conflict")
        self.assertEqual(d["target_round"], 1)
        self.assertTrue(d["state"]["done"])

    def test_repeated_steps_credit_each_task_once(self):
        """多轮 + 暂停 + 重试混跑：每轮贡献与各卡处理量按实际派发入账，每项只记一次。"""
        sid, st = self._sid(sample="skewed", caps=(4, 4, 4))
        gen = st["generation"]
        ops = 0
        while True:
            cur = self.client.get(f"/api/sessions/{sid}").get_json()["state"]
            if cur["done"]:
                break
            ops += 1
            op_id = f"op-seq-{ops}"
            pause = 0 if ops == 2 else None
            body = dict(op_id=op_id, pause_card=pause, expected_round=cur["round_no"], generation=gen)
            d = self._step(sid, **body).get_json()
            # 同一个操作被重复发送两次，第二次必须重放而非再跑一轮
            d2 = self._step(sid, **body).get_json()
            self.assertTrue(d2["replayed"])
            self.assertEqual(d2["state"]["round_no"], d["state"]["round_no"])
            if ops > 12:
                self.fail("推进次数异常")
        final = self.client.get(f"/api/sessions/{sid}").get_json()["state"]
        self.assertTrue(final["done"])
        ig = final["integrity"]
        self.assertTrue(ig["all_once"])
        self.assertEqual(ig["executed"], 48)
        self.assertEqual(ig["unique_executed"], 48)
        self.assertEqual(sum(final["card_totals"]), 48)
        for r in final["rounds"]:
            self.assertEqual(r["processed"], sum(c["processed"] for c in r["cards"]))
            self.assertEqual(r["processed"], sum(len(c["tasks"]) for c in r["cards"]))
        # 暂停卡那一轮确实是 0 且没有被重复计入
        paused_rounds = [r for r in final["rounds"] if r["paused_card"] == 0]
        self.assertEqual(len(paused_rounds), 1)
        self.assertEqual(paused_rounds[0]["cards"][0]["processed"], 0)
        self.assertLess(final["final_diff"], 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
