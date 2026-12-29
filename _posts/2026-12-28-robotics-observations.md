---
title: "Some Observations and Reflections on Robotics"
date: "2026-12-28"
description: "Recent observations and reflections on robotics: the state of the field, the turn from action scaling to reasoning scaling, how much RL really needs, the hard parts of simulation and world models, and the still-open question of a scaling recipe for embodied AI."
category: "tech"
tags: ["AI", "robotics", "reflection"]
preview_image: "/assets/img/posts/robotics-observations/weiya-slide.jpg"
preview_alt: "A slide from the Research AI+ embodied-AI year-end gathering: \"Embodiment × System 0 × Scaffold × VLM codesign. 数据闭环依然是未来的关键，可靠本体，可靠的，可理解的决策接口是现在的卡点\" (the data flywheel is still the key to the future; reliable robot bodies and reliable, interpretable decision interfaces are the bottleneck today)."
---

## 01 / The Robotics Crowd

- Name tags from companies such as AgiBot drew far more attention than tags reading Fudan, SJTU, or AI Lab.
- Two groups of people work on robotics: those trained in classical motion control and those coming from computer vision. Their technical perspectives differ a lot, yet both are now thinking about RUA.
- RUA is hot, but for now, real deployments are still overwhelmingly dominated by VLAs and grippers.
- Everyone is talking about "big-sleep theory."
- Whether you come from classical control or switched over from CV, the field feels somewhat overcrowded. I also came across a few interesting RUA-related works, and I hope we will see more paradigm-shifting work later on.

## 02 / From Action Scaling to Reasoning Scaling

- When GPT-6 Astra controls a robot, it really likes to triangulate, explicitly using the camera's intrinsic and extrinsic parameters for spatial reasoning.
- PEAR demonstrates the potential of a 27B open-source model; Fast-RUA goes further, reaching sub-second decisions with 3D tools + Code as Action + SFT + RL.
- But Astra's chain of thought is not visible, and the same is true of other frontier models. That is why the occasional summaries we do get are actually well suited for learning (they are short enough).
- Moving from action scaling to reasoning scaling can bring richer intermediate supervision, better interpretability, and a more natural alignment with Internet pretraining. The catch is that language describes physical states far less well than the state itself does.

## 03 / RL

- On a single task, RL may need far less algorithmic complexity than expected. A rule of thumb: if SFT gets you to 80 points, RL often has a chance to push you past 90. What is missing is RL environments general enough to support generalization.
- In Fast-RUA's ablations, going straight to RL makes the CoT grow rapidly; SFT on concise reasoning first is crucial for training efficiency.

## 04 / Simulation & World Model

- Building a simulator feels a bit like the intuition behind P vs NP: solving and verifying are highly asymmetric in difficulty.
- Visual similarity hides three independent kinds of error: Representation, Dynamics, and Behavior.
- Is the agent pleasing the simulation, or reality?
- Is simulation enough to support continuous self-improvement?

## 05 / What's the Scaling Recipe?

Friends working on data collection are anxious too: how much will the data assets we accumulate today be worth under the next generation of technical approaches?

Do General Intelligence and Physical Intelligence need to share the same scaling recipe? The answer will largely decide whether embodied-AI startups still have a chance.

Let me close with two lines borrowed from the report:

> Embodiment × System 0 × Scaffold × VLM codesign
>
> The bottlenecks of "physical intelligence" seem to lie outside intelligence itself.
