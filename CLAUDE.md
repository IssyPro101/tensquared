# tensquared

tensquared teaches an SO-101 robot arm new skills. A Claude agent builds a MuJoCo scene, writes a
privileged teacher, records demos, trains an ACT student, improves it with DAgger, adds it to a
skill library, and chains skills into missions in simulation or on the real arm. README.md has
the full tour; this file is what you need to work on the code.

## Commands

```bash
.venv/bin/python -m tensquared.server                  # dashboard on http://localhost:8765 (TENSQUARED_PORT to change)
cd web && npm run build                          # rebuild the dashboard after editing web/src
.venv/bin/python tests/test_agent.py             # agent loop against a scripted fake Claude
.venv/bin/python tests/test_hardware.py          # SO-101 driver against a fake servo bus
.venv/bin/python tests/test_llm_tools.py         # RL LLM controller bridge against a fake OpenAI server
.venv/bin/python -m tensquared.cli diagnose --task sort_cubes --n 8   # same state x every instruction; seen vs unseen error
.venv/bin/python -m tensquared.cli --help              # every pipeline stage as a command
.venv/bin/python -m tensquared.cli teacher-check --task pick_cube --n 10
.venv/bin/python -m tensquared.cli loop --task sort_cubes --rounds 2
.venv/bin/python -m tensquared.cli robot-deploy --task sort_cubes --version 2 --seconds 6 --target sim --instruction "put the red cube in the bin"
```

Long jobs (demos, training, loops) take 10 to 30 minutes on an M1 Pro: run them in the background.
`TENSQUARED_WORKSPACE` points the platform at another workspace folder, which is useful for experiments.

## Conventions

- State and action are 6 numbers: 5 joint angles in radians (zero = every link straight up, the
  SO-101 calibration reference pose) and the gripper opening, 0 closed to 1 open.
- `workspace/` holds everything generated (tasks copied from `tensquared/default_tasks/`, episodes,
  checkpoints, videos, agent sessions, robot calibration). It is git-ignored. Delete it to start clean.
- One job runs at a time; the dashboard runs every job as a `tensquared.cli` subprocess (`tensquared/jobs.py`).
  Jobs read chat messages, approvals and button presses from a JSONL inbox (`TENSQUARED_INBOX`).
- Teachers are Python files built from helpers in `tensquared/sim/teach.py`; they must be reactive (act
  from the current privileged state only) so they can label DAgger states.
- Every run on the real arm needs the user's approval in the UI, and the agent refuses if no arm is
  configured and calibrated. Keep it that way.
- The Anthropic API key lives only in server memory. Never write it to disk.
- The agent uses `claude-opus-5-5` by default (`claude-sonnet-5-5` optional) via the `anthropic`
  SDK: streaming, adaptive thinking, eager tool input streaming with manual validation in
  `tensquared/agent.py`.
- Docs and code don't cite or link papers or articles.
- `external/RL_training_SO101` is a git submodule (`git submodule update --init`): GRPO training of a
  text LLM controller, run on a CUDA cluster with its own pinned deps. tensquared only imports its
  `so101_rl/prompts.py`; `tensquared/policies/llm_tools.py` runs the model as the `llm_tools` policy in sim
  only (it reads privileged object positions via `pipeline.policy_obs`). See docs/llm_controller.md.

## Current state (2026-12-05)

- Everything is built and checked in the browser. The real SO-101 driver, the real Claude API (no
  key was available) and π0.5 are untested.
- No skill is good yet. `sort_cubes` ("put the {color} cube in the bin") reached 7% (v1) and 13% (v2);
  DAgger rounds made it worse (v3: 7%).
- Diagnosis:
  1. **The student ignores the instruction.** Given the same start state with each of the three
     instructions, it goes to the same cube every time (8/24 right = chance). The word tokens do reach
     the model; it learned a shortcut, because every demo has a different start state, so images alone
     identify the trajectory. The colour word is also only 1/7 of the averaged instruction embedding
     (`ACT._instr` in `tensquared/policies/act.py`).
  2. **It memorizes the demos.** Open-loop action error is about 0.013 rad on training episodes and
     0.03 to 0.05 rad on unseen start states (gripper 8× worse). Failures stop 2 to 5 cm short of cubes.

## Next step: fix sort_cubes

1. Paired demos: record each start seed once per variable value (same scene, all three colours) in
   `pipeline.generate_demos`, so only the instruction distinguishes the trajectories.
2. Instruction as separate tokens: feed each word embedding into the transformer encoder as its own
   token (with positions) instead of the masked mean in `ACT._instr`.
3. More data, from scratch: about 300 paired demos, train from scratch with more steps instead of
   short fine-tunes.
4. Verify before DAgger: same start state × three instructions should reach the named cube; compare
   open-loop error on seen vs unseen start states. Then run DAgger rounds.
