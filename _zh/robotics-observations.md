---
title: "关于 Robotics 的一些观察与思考"
date: "2026-12-28"
slug: "robotics-observations"
description: "最近对 robotics 的一些观察和思考：圈子里的现状，从 action scaling 转向 reasoning scaling，RL 的门槛，仿真与世界模型的难点，以及具身智能的 scaling recipe 还悬而未决。"
category: "tech"
tags: ["AI", "robotics", "reflection"]
preview_image: "/assets/img/posts/robotics-observations/weiya-slide.jpg"
preview_alt: "Research AI+ 具身年度尾牙上的一页幻灯片：“Embodiment × System 0 × Scaffold × VLM codesign。数据闭环依然是未来的关键，可靠本体，可靠的，可理解的决策接口是现在的卡点”。"
---

## 01 / Robotics 圈子

- 智元等公司的名贴，得到的关注远大于复交、AI Lab 的 tag。
- 做 robotics 的有两拨人：传统运控出身的和 CV 出身的。两边的技术视角差异很大，但现在都在思考 RUA。
- RUA 很火，但现阶段的落地依然是 VLA 和夹爪绝对主导。
- 大家都在大谈大睡理论。
- 无论是传统运控还是从 CV 转过来的人，这片领域都有些 overcrowded。也看到了几篇有趣的 RUA 相关工作，希望后续能做出更有范式革新的东西。

## 02 / From Action Scaling to Reasoning Scaling

- GPT-6 Astra 操控机器人时非常喜欢做三角测量，显式地利用相机内外参进行空间推理。
- PEAR 验证了 27B 开源模型的潜力；Fast-RUA 更进一步，通过 3D tools + Code as Action + SFT + RL 实现了亚秒级决策。
- 但是 Astra 本身的思维链不可见，其他 frontier model 也是如此。所以零星获得的summary也恰恰很适合学习（足够短）。
- 从 action scaling 转向 reasoning scaling，可以引入更丰富的中间监督、更好的可解释性，也能和 Internet pretraining 更自然地对齐。只是，语言对物理状态的表达能力远不如 state 本身。

## 03 / RL

- 单任务上，对 RL 算法复杂度的要求可能远低于预期。一个经验判断是：SFT 能做到 80 分，RL 往往就有机会刷到 90+，只是还没有足够 general 的 RL 环境来支撑泛化。
- Fast-RUA 的消融显示，直接上 RL 会让 CoT 迅速变长；先用 concise reasoning 做 SFT，对训练效率非常关键。

## 04 / Simulation & World Model

- 搭仿真有点像 P vs NP 的直觉：求解与验证的难度高度不对称。
- Visual similarity 掩盖了三类相互独立的错误：Representation、Dynamics、Behavior。
- Agent 究竟是在迎合 simulation，还是在迎合 reality？
- Simulation 是否足以支撑 continuous self-improvement？

## 05 / What's the Scaling Recipe?

做数采的朋友也很焦虑：今天积累的数据资产，到了下一代技术路线下还值多少钱？

General Intelligence 和 Physical Intelligence 是否需要共享同一套 scaling recipe？这个问题很大程度上决定了具身初创公司是否还有机会。

最后借用报告中的两句话：

> Embodiment × System 0 × Scaffold × VLM codesign
>
> 「物理智能」的卡点，似乎都在智能之外。
