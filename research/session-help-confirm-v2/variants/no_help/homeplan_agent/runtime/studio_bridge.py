"""Private stdio transport between the HomePlan CLI and the operator studio."""

import json
import math
import os
import signal
from contextlib import contextmanager
import sys
import time
from pathlib import Path
from uuid import uuid4

from homeplan_agent.runtime.human_dialogue import HumanReply

PREFIX = "HOMEPLAN_STUDIO "


def worker_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}:{stat[19]}"
    except (OSError, IndexError):
        return None


class StudioDialogue:
    def __init__(self, frame_path):
        self.frame_path = Path(frame_path)
        self.last_frame = 0.0
        self.targets = []
        self.redraw = None
        mailbox = os.getenv("HOMEPLAN_STUDIO_MAILBOX")
        self.mailbox = Path(mailbox) if mailbox else None
        self.retain_scene = self.mailbox is not None
        self.task_stop_requested = False
        self.command_offset = 0
        if self.mailbox:
            signal.signal(signal.SIGUSR1, self._request_task_stop)

    def _request_task_stop(self, signum, frame):
        self.task_stop_requested = True

    @contextmanager
    def execution_scope(self):
        if self.mailbox:
            yield lambda: self.task_stop_requested
            return
        stopped = False
        def stop(signum, frame):
            nonlocal stopped
            stopped = True
            self.session_stop_requested = True
        previous = signal.signal(signal.SIGINT, stop)
        try:
            yield lambda: stopped
        finally:
            signal.signal(signal.SIGINT, previous)

    def emit(self, kind, **data):
        content = json.dumps({"kind": kind, **data}, ensure_ascii=False)
        if self.mailbox:
            with (self.mailbox / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(content + "\n")
        else:
            print(PREFIX + content, flush=True)

    def _commands(self):
        if self.mailbox is None:
            yield from sys.stdin
            return
        with (self.mailbox / "commands.jsonl").open("rb") as stream:
            stream.seek(self.command_offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    stream.seek(self.command_offset)
                    time.sleep(.12)
                    continue
                self.command_offset = stream.tell()
                yield line

    def ask(self, question, choices, detail=""):
        return self.ask_request(question, choices, detail=detail, interaction_type="generic")

    def ask_request(self, question, choices, *, detail="", interaction_type, **metadata):
        request = dict(
            id=uuid4().hex, question=question, choices=choices, detail=detail,
            interaction_type=interaction_type, **metadata,
        )
        if self.task_stop_requested and interaction_type != "continuation":
            return HumanReply("cancel")
        self.emit("request", request=request)
        for line in self._commands():
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if not isinstance(reply, dict) or reply.get("id") != request["id"]:
                continue
            kind, value = reply.get("kind"), reply.get("value", "")
            if kind == "cancel":
                answer = HumanReply("cancel")
            elif isinstance(value, str) and kind == "choice" and value in choices:
                answer = HumanReply(kind, value)
            elif (
                isinstance(value, str)
                and kind == "text"
                and request.get("allow_text") is not False
                and 0 < len(value.strip()) <= 2000
            ):
                answer = HumanReply(kind, value.strip())
            else:
                continue
            self.emit(
                "reply",
                request_id=request["id"], interaction_type=interaction_type,
                plan_sha256=request.get("plan_sha256"),
                continuation=interaction_type == "continuation",
                question=question,
                answer=choices[answer.value]
                if kind == "choice"
                else answer.value or "停止本次任务",
            )
            return answer
        return HumanReply("cancel")

    def finish(self, status):
        self.emit("finish", message=status)

    def plan(self, result):
        affordance = result.get("affordance_report") or {}
        self.targets = []
        for role, field in (("操作对象", "source_object"), ("目的地", "target_object")):
            obj = affordance.get(field) or {}
            if obj.get("object_id"):
                self.targets.append({"role": role, "id": obj["object_id"],
                                     "label": obj.get("category") or obj["object_id"].split("|")[0]})
        interpretation = (result.get("grounding_context") or {}).get("interpretation") or {}
        constraints = [c["description"] for c in interpretation.get("task_constraints", [])
                       if c.get("description")]
        steps = []
        for step in result.get("task_graph", {}).get("steps", []):
            args = step.get("args", {})
            steps.append(
                {
                    "skill": step["skill"],
                    "description": step.get("expected_result") or "",
                    "target": args.get("target") or args.get("object_id"),
                }
            )
        self.emit("plan", status=result.get("status"), steps=steps,
                  targets=self.targets, constraints=constraints)
        if self.redraw:
            self.redraw()

    def begin_turn(self, number, command):
        self.task_stop_requested = False
        self.targets = []
        self.emit("turn", number=number, task=command)
        if self.redraw:
            self.redraw()

    def preferences(self, matches):
        self.emit("preferences", items=[{"scope": m.scope, "quote": m.source_quote,
                                        "conflict": m.needs_clarification, "value": m.resolved_value}
                                       for m in matches if m.matched])

    def turn_result(self, result, record, directory):
        if self.redraw:
            self.redraw()
        check = (result.get("ai2thor_execution") or {}).get("goal_check") or {}
        errors = (result.get("validation_report") or {}).get("errors") or []
        recovered = []
        report = directory / "execution.json"
        if report.is_file():
            for step in json.loads(report.read_text(encoding="utf-8")).get("step_results", []):
                if step.get("success") and any(a.get("success") is False for a in step.get("low_level_actions", [])):
                    recovered.append(step["skill"])
        self.emit("outcome", record=record, reason=result.get("halt_reason"),
                  unsafe=result.get("task_type") == "unsafe_task",
                  receipt=result.get("preference_status"), recovered=recovered,
                  trajectory=check.get("trajectory"),
                  audit_consistent=(result.get("ai2thor_execution") or {}).get("audit_consistent"),
                  checks={key: check.get(key, []) for key in ("satisfied_goals", "unsatisfied_goals")},
                  errors=[e["message"] for e in errors if isinstance(e, dict) and e.get("message")],
                  reports=[name for name in ("plan.json", "execution.json", "scene.json", "checkpoint.json")
                           if (directory / name).is_file()])

    def connect_camera(self, manager):
        from PIL import Image, ImageDraw

        controller = manager.controller
        original_step = controller.step
        center = controller.last_event.metadata["sceneBounds"]["center"]
        position = {"x": center["x"], "y": 2.5, "z": center["z"] + 1.6}
        rotation = {"x": math.degrees(math.atan2(1.6, 1.6)), "y": 180, "z": 0}
        event = original_step(
            action="AddThirdPartyCamera",
            position=position,
            rotation=rotation,
            fieldOfView=95,
        )

        latest = [event, "场景就绪"]

        def capture(observed, action, force=False):
            latest[:] = [observed, action]
            metadata = observed.metadata
            agent = metadata["agent"]["position"]
            self.emit("observation", action=action, success=metadata.get("lastActionSuccess"),
                      position={k: round(agent[k], 2) for k in ("x", "z")},
                      inventory=[o.get("objectType", o.get("objectId"))
                                 for o in metadata.get("inventoryObjects") or []],
                      objects=len(metadata.get("objects", [])))
            now = time.monotonic()
            if not force and now - self.last_frame < 0.32:
                return
            cameras = observed.third_party_camera_frames
            image = Image.fromarray(cameras[0] if cameras else observed.frame).convert("RGB")
            mask_views = observed.third_party_instance_masks if cameras else [observed.instance_masks]
            if mask_views and mask_views[0] is not None:
                draw = ImageDraw.Draw(image)
                for number, obj in enumerate(self.targets, 1):
                    try:
                        mask = mask_views[0][obj["id"]]
                    except KeyError:
                        continue
                    if mask is None or not mask.any():
                        continue
                    box = Image.fromarray(mask).getbbox()
                    if box:
                        x, y = box[:2]
                        draw.rectangle(box, outline="#ffdc67", width=2)
                        draw.rectangle((x,y,x+15,y+15), fill="#182d26")
                        draw.text((x+4,y+1), str(number), fill="white")
            image.thumbnail((720, 540))
            tmp = self.frame_path.with_suffix(".tmp")
            image.save(tmp, format="JPEG", quality=82)
            tmp.replace(self.frame_path)
            self.last_frame = now
            self.emit("frame", camera="第三人称" if cameras else "第一人称")

        def publish(observed, action, force=False):
            try:
                capture(observed, action, force)
            except (OSError, ValueError, KeyError, AttributeError) as exc:
                self.emit("warning", message=f"画面暂未更新：{exc}")

        self.redraw = lambda: publish(*latest, force=True)
        self.redraw()

        def camera_step(*args, **kwargs):
            observed = original_step(*args, **kwargs)
            action = kwargs.get("action", args[0] if args else "step")
            if isinstance(action, dict):
                action = action.get("action", "step")
            if action not in {"GetReachablePositions", "GetInteractablePoses"}:
                publish(observed, action)
            return observed

        controller.step = camera_step
