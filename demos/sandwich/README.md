# AI2-THOR 三明治装盘

[全局机位煎蛋版](eggwide02/egg-sandwich.mp4) · [199 个执行回执](eggwide02/session.json) · [双馅修改版](showcase/sandwich.mp4) · [交互记录](showcase/session.json)

在 A40 项目根目录、`planning` 环境中运行。已有视频可直接播放。重新运行会调用 Qwen API。

```bash
mkdir -p work
run_dir="work/egg-sandwich-$(date +%Y%m%d-%H%M%S)"
PYTHONPATH=. python demos/sandwich/egg_demo.py --showcase --out "$run_dir"
python demos/sandwich/egg_render.py "$run_dir"
```

去掉 `--showcase` 即可自行对话。可先要求加入番茄和生菜，审阅时改口“只留番茄，生菜留在原处”，确认后再问“刚才取消的食材动过吗？”。渲染脚本按预设场次编排字幕。复现早期无蛋版时换用 `demo.py` 和 `render.py`，另选新的输出目录。

演示复用项目的场景图、对话和计划确认。煎蛋版在同一厨房内核对鸡蛋熟度、关火、夹层顺序、受保护食材和空手终态。三明治技能为演示专用，末端叠放用仿真定位，不代表通用 Studio 已具备机械臂精细操作能力。
