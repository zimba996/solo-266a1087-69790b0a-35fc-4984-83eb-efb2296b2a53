"""Flask 后端：MoE 专家并行试跑页。

提供：
* ``GET /``                 演示页面；
* ``GET /api/meta``         固定结构常量与内置样例；
* ``POST /api/sessions``    用 token 特征 + 三卡 cap + 副本份数创建试跑会话；
* ``GET /api/sessions/<id>`` 读取完整状态；
* ``POST /api/sessions/<id>/step``   推进一轮（可指定一张卡本轮暂停）；
* ``POST /api/sessions/<id>/run``     不暂停运行到完成；
* ``POST /api/sessions/<id>/reset``   按原配置重置进度；
* ``POST /api/sessions/<id>/verify``  与不限额单机前向核对最大误差。

会话保存在进程内存中（演示用）；核心逻辑全部在 ``moe_engine.py``，
测试与 ``scripts/verify_demo.py`` 直接复用同一引擎。
"""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from moe_engine import (
    COPY_BUDGETS,
    MAX_BATCH,
    MAX_CAP,
    N_CARDS,
    N_EXPERTS,
    D_MODEL,
    ConfigError,
    EngineFinished,
    MoEEngine,
    build_samples,
    evaluate_copy_budgets,
)

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.json.ensure_ascii = False  # 中文 JSON 直接输出

DEFAULT_CAPS = [4, 4, 4]
DEFAULT_COPIES = 4

# sid -> {"engine": MoEEngine, "whatif": list[dict], "generation": int}
# generation（代次）在每次 reset 时 +1：迟到的旧请求带着旧代次，服务端据此判定
# “试跑已被重置”，而不会把已经清零的试跑又推进一步。
SESSIONS: dict[str, dict[str, Any]] = {}
SESSION_LOCK = threading.Lock()
MAX_SESSIONS = 24


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def _client_caps(body: dict[str, Any]) -> list[int]:
    caps = body.get("pair_caps", DEFAULT_CAPS)
    if not isinstance(caps, list) or len(caps) != N_CARDS:
        raise ConfigError("必须提供三张卡的每轮 token-专家对数上限 pair_caps=[c0,c1,c2]")
    out: list[int] = []
    for c, v in enumerate(caps):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        if float(v) != int(v):
            raise ConfigError(f"卡 {c} 的上限必须是整数")
        iv = int(v)
        if not (1 <= iv <= MAX_CAP):
            raise ConfigError(f"卡 {c} 的每轮 pair 上限需在 1~{MAX_CAP} 之间")
        out.append(iv)
    return out


def _client_copies(body: dict[str, Any]) -> int:
    total = body.get("total_copies", DEFAULT_COPIES)
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        raise ConfigError("专家权重总份数必须是 4、5 或 6")
    if float(total) != int(total) or int(total) not in COPY_BUDGETS:
        raise ConfigError("专家权重总份数只能是 4、5 或 6")
    return int(total)


def _payload(rec: dict[str, Any], sid: str) -> dict[str, Any]:
    state = rec["engine"].to_dict(rec["whatif"])
    state["session_id"] = sid
    state["generation"] = rec["generation"]
    return state


def _op_id(body: dict[str, Any]) -> str | None:
    """客户端操作 id（重试时保持不变）。缺省表示旧版非幂等请求。"""
    raw = body.get("op_id")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw or len(raw) > 128:
        raise ConfigError("op_id 必须是非空字符串（≤128 字符）")
    return raw


def _expected_round(body: dict[str, Any]) -> int | None:
    raw = body.get("expected_round")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ConfigError("expected_round 必须是非负整数")
    return raw


def _generation(body: dict[str, Any]) -> int | None:
    raw = body.get("generation")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ConfigError("generation 必须是非负整数")
    return raw


def _new_session_record(eng: MoEEngine, whatif: list[dict[str, Any]]) -> dict[str, Any]:
    # generation：每次 reset +1，迟到请求据此判定失效。
    # ops：已执行操作日志（按 op_id 幂等重放）；round_ops：每轮由哪个 op 占据。
    return {
        "engine": eng, "whatif": whatif, "generation": 0,
        "ops": {}, "round_ops": {}, "reset_ops": set(),
    }


def _remember_op(rec: dict[str, Any], op_id: str, target_round: int,
                 pause_card: int | None, applied_round: int) -> None:
    rec["ops"][op_id] = {
        "target_round": target_round,
        "pause_card": pause_card,
        "round": applied_round,
        "generation": rec["generation"],
    }
    rec["round_ops"][applied_round] = op_id
    # 演示规模下轮次很少，仍做上限保护，避免异常客户端无限生成 op_id。
    while len(rec["ops"]) > 500:
        rec["ops"].pop(next(iter(rec["ops"])))


def _append_run_rounds(rec: dict[str, Any], first_round: int, last_round: int) -> None:
    """run 也占据轮次，用于把“目标轮被别的操作占用”与“原操作已执行”区分开。"""
    for rno in range(first_round, last_round + 1):
        rec["round_ops"].setdefault(rno, None)


def _stale_response(rec: dict[str, Any], sid: str, gen: int, current_gen: int,
                    reason: str = "reset", target_round: int | None = None):
    eng: MoEEngine = rec["engine"]
    if reason == "reset":
        msg = (
            f"试跑已被重置（本次操作来自重置前的代次 {gen}，服务端当前代次 {current_gen}），"
            f"本次操作已失效；已同步服务端进度（第 {eng.round_no} 轮）。"
        )
    else:
        msg = (
            f"服务端当前进度为第 {eng.round_no} 轮，落后于操作时的第 {reason} 轮，"
            f"本次操作无法安全补做；已同步服务端进度，请按当前进度重新操作。"
        )
    return jsonify({
        "error": msg,
        "code": "reset" if reason == "reset" else "stale",
        "replayed": False,
        "target_round": target_round,
        "applied_round": None,
        "applied_pause_card": None,
        "state": _payload(rec, sid),
    }), 409


def _conflict_response(rec: dict[str, Any], sid: str, expected: int, occupant_op: str | None):
    eng: MoEEngine = rec["engine"]
    occupant = rec["ops"].get(occupant_op) if occupant_op else None
    if occupant is not None:
        pc = occupant["pause_card"]
        who = "暂停卡 X 并推进".replace("X", str(pc)) if pc is not None else "正常推进一轮"
        detail = f"第 {expected} 轮已由其他操作（{who}）执行"
    else:
        detail = f"第 {expected} 轮已由其他操作执行"
    return jsonify({
        "error": (
            f"轮次冲突：{detail}，本次操作未执行；当前已到第 {eng.round_no} 轮，已同步服务端进度。"
        ),
        "code": "conflict",
        "replayed": False,
        "target_round": expected,
        "applied_round": None,
        "applied_pause_card": None,
        "occupied_by_pause_card": None if occupant is None else occupant["pause_card"],
        "state": _payload(rec, sid),
    }), 409


def _get_record(sid: str) -> dict[str, Any]:
    rec = SESSIONS.get(sid)
    if rec is None:
        raise KeyError(sid)
    return rec


@app.errorhandler(ConfigError)
def _handle_config_error(exc: ConfigError):
    return jsonify({"error": str(exc)}), 400


@app.errorhandler(KeyError)
def _handle_missing_session(exc: KeyError):
    return jsonify({"error": f"会话不存在或已过期：{exc.args[0]}，请重新应用配置"}), 404


# ---------------------------------------------------------------------------
# 页面与元信息
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "moe-expert-parallel-demo"})


@app.get("/api/meta")
def meta():
    samples = build_samples()
    return jsonify({
        "d_model": D_MODEL,
        "n_experts": N_EXPERTS,
        "n_cards": N_CARDS,
        "copy_budgets": list(COPY_BUDGETS),
        "max_batch": MAX_BATCH,
        "max_cap": MAX_CAP,
        "default_pair_caps": DEFAULT_CAPS,
        "default_total_copies": DEFAULT_COPIES,
        "samples": list(samples.values()),
    })


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------
@app.post("/api/sessions")
def create_session():
    body = request.get_json(silent=True) or {}
    features = body.get("features")
    sample_id = body.get("sample_id")
    if features is None:
        if sample_id in build_samples():
            features = build_samples()[sample_id]["features"]
        elif sample_id is None:
            features = build_samples()["skewed"]["features"]
        else:
            raise ConfigError(f"未知样例：{sample_id}")

    caps = _client_caps(body)
    total_copies = _client_copies(body)

    # 引擎构造即完成校验、门控路由、副本规划与任务分片（不执行专家网络）。
    eng = MoEEngine(features, caps, total_copies)
    whatif = evaluate_copy_budgets(eng.x, caps)

    sid = uuid.uuid4().hex[:12]
    with SESSION_LOCK:
        SESSIONS[sid] = _new_session_record(eng, whatif)
        # 简单的会话上限保护：丢弃最旧会话。
        while len(SESSIONS) > MAX_SESSIONS:
            old_sid = next(iter(SESSIONS))
            SESSIONS.pop(old_sid, None)
    return jsonify({"state": _payload(SESSIONS[sid], sid)})


@app.get("/api/sessions/<sid>")
def get_session(sid: str):
    with SESSION_LOCK:
        return jsonify({"state": _payload(_get_record(sid), sid)})


def _apply_step(rec: dict[str, Any], sid: str, pause_card: int | None,
                expected: int | None, op_id: str | None, gen: int | None):
    """在会话锁内执行/重放一次推进操作。协议要点：

    * ``expected_round`` 是点击时页面看到的轮次，目标轮 = expected + 1；
    * 同一 ``op_id`` 的重试只会执行一次：已执行则重放并回报当时的轮次/暂停卡；
    * 目标轮被别的操作占据 -> 409 ``conflict``；代次不符（曾重置）-> 409 ``reset``；
    * 无论哪种结果都返回服务端当前完整状态，前端据此同步进度。
    """
    eng: MoEEngine = rec["engine"]
    current_gen = rec["generation"]

    # 1) 重置前的迟到请求：直接失效，绝不再推进已清零的试跑。
    if gen is not None and gen != current_gen:
        return _stale_response(rec, sid, gen, current_gen)

    # 2) 同一操作的重试：确认它是否已经执行过。
    if op_id is not None and op_id in rec["ops"]:
        applied = rec["ops"][op_id]
        return jsonify({
            "state": _payload(rec, sid),
            "replayed": True,
            "applied_round": applied["round"],
            "applied_pause_card": applied["pause_card"],
            "target_round": applied["target_round"],
        }), 200

    # 3) 规范目标轮；缺省 expected_round 的旧客户端照旧推进一轮。
    target = None if expected is None else expected + 1

    if eng.done:
        if expected is None or expected >= eng.round_no:
            return jsonify({
                "error": "整批已完成，请重置或新建试跑",
                "code": "done",
                "replayed": False,
                "target_round": target,
                "state": _payload(rec, sid),
            }), 409
        # 客户端点击时目标轮早已被其它操作（如“运行至完成”）执行。
        return _conflict_response(rec, sid, target, rec["round_ops"].get(target))

    if expected is not None and eng.round_no < expected:
        # 服务端进度反而落后于客户端所见（例如会话被重新创建）：不能盲补。
        return _stale_response(rec, sid, gen, current_gen, reason=str(expected), target_round=target)

    if expected is not None and eng.round_no > expected:
        occupant = rec["round_ops"].get(target)
        if occupant == op_id and op_id is not None:
            # 理论上前面的重放分支已覆盖；保底再确认一次。
            applied = rec["ops"][op_id]
            return jsonify({
                "state": _payload(rec, sid),
                "replayed": True,
                "applied_round": applied["round"],
                "applied_pause_card": applied["pause_card"],
                "target_round": applied["target_round"],
            }), 200
        # 目标轮已被别的操作占用（含 run_all 占据的轮次）。
        return _conflict_response(rec, sid, target, occupant)

    # 4) 目标轮尚未执行：补做原操作一次。
    try:
        report = eng.step(paused_card=pause_card)
    except EngineFinished:
        return jsonify({
            "error": "整批已完成，请重置或新建试跑",
            "code": "done",
            "replayed": False,
            "state": _payload(rec, sid),
        }), 409

    applied_round = report["round"]
    if op_id is not None:
        _remember_op(rec, op_id, target if target is not None else applied_round,
                     pause_card, applied_round)
    else:
        rec["round_ops"].setdefault(applied_round, None)
    return jsonify({
        "state": _payload(rec, sid),
        "replayed": False,
        "applied_round": applied_round,
        "applied_pause_card": pause_card,
        "target_round": target if target is not None else applied_round,
    }), 200


@app.post("/api/sessions/<sid>/step")
def step_session(sid: str):
    body = request.get_json(silent=True) or {}
    pause_card = body.get("pause_card")
    if pause_card is not None:
        if isinstance(pause_card, bool) or not isinstance(pause_card, int) or not (0 <= pause_card < N_CARDS):
            raise ConfigError("pause_card 必须是 null、0、1 或 2")
    op_id = _op_id(body)
    expected = _expected_round(body)
    gen = _generation(body)
    with SESSION_LOCK:
        rec = _get_record(sid)
        return _apply_step(rec, sid, pause_card, expected, op_id, gen)


@app.post("/api/sessions/<sid>/run")
def run_session(sid: str):
    body = request.get_json(silent=True) or {}
    gen = _generation(body)
    with SESSION_LOCK:
        rec = _get_record(sid)
        if gen is not None and gen != rec["generation"]:
            return _stale_response(rec, sid, gen, rec["generation"])
        eng: MoEEngine = rec["engine"]
        first = eng.round_no + 1
        eng.run_all()
        _append_run_rounds(rec, first, eng.round_no)
        return jsonify({"state": _payload(rec, sid)})


@app.post("/api/sessions/<sid>/reset")
def reset_session(sid: str):
    with SESSION_LOCK:
        rec = _get_record(sid)
        old = rec["engine"]
        eng = MoEEngine(old.x, old.caps, old.total_copies)
        rec["engine"] = eng
        rec["whatif"] = evaluate_copy_budgets(eng.x, eng.caps)
        # 代次递增：重置前已发出、重置后才到达的请求全部失效。
        rec["generation"] += 1
        rec["ops"].clear()
        rec["round_ops"].clear()
        return jsonify({"state": _payload(rec, sid)})


@app.post("/api/sessions/<sid>/verify")
def verify_session(sid: str):
    body = request.get_json(silent=True) or {}
    gen = _generation(body)
    with SESSION_LOCK:
        rec = _get_record(sid)
        if gen is not None and gen != rec["generation"]:
            return _stale_response(rec, sid, gen, rec["generation"])
        eng: MoEEngine = rec["engine"]
        diff = eng.max_abs_diff()
        return jsonify({
            "max_abs_diff": diff,
            "matches": bool(diff < 1e-9),
            "done": eng.done,
            "completed_tokens": sum(eng.token_done),
            "total_tokens": eng.b,
            "executed_tasks": len(eng.executed_ids),
            "total_tasks": eng.total_tasks,
        })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True)
