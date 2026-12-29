---
title: "Proofs as Observations"
date: "2026-09-30"
description: "A question about AI and mathematics: could the proofs we obtain become the starting point for what we understand?"
category: "musings"
tags: ["mathematics", "AI", "reflection"]
preview_image: "/assets/img/posts/proofs-as-observations/proofs-as-observations.png"
preview_alt: "A cycle of conjectures, verified AI proofs, observations, and mathematical understanding."
---
## What happens after an AI produces a proof?

Much of the discussion concerns whether the proof is correct, elegant, or genuinely useful. I have been wondering about a further possibility:

**Mathematics could remain deductive in justification while becoming more empirical in how we discover structures and form theories.**

Discussions about AI proofs often turn to elegance and understanding. A machine might produce a correct argument that is long, awkward, or difficult to learn from. That seems like a limitation. But perhaps such a proof could also be a beginning.

### Proofs as observations

In the past, we could only observe small examples or special cases that humans can handle by hand. With AI, observation can be extended to a far larger scale. The intermediate objects, reductions, and constructions of complex counterexamples become material to study. They are the phenomena of mathematical principles, and observations that can scale up.

```mermaid
flowchart TD
    A["Mathematician: ask related questions<br/>and propose conjectures from partial knowledge"]
    B["AI assistant: seek proofs or counterexamples<br/>Verify results before treating them as observations"]
    C["Mathematician: synthesize observations<br/>Find shared constructions and limits of validity"]
    D["Distill concepts and prove general theorems<br/>Deepen understanding of the mathematical object"]
    A --> B --> C --> D
    C -->|Design further mathematical experiments| A
    D -->|Ask new questions| A
```

Like observations that helped physicists develop thermodynamics, verified proofs and counterexamples can guide mathematicians toward underlying structures. Summarizing these observations and testing further conjectures creates a cycle of discovery; advances in AI can make this cycle easier to repeat at scale.

> Terence Tao's [brief tour of the Equational Theories Project](https://terrytao.wordpress.com/2024/10/12/the-equational-theories-project-a-brief-tour/) gives a concrete example of exploring a large family of mathematical questions with machine assistance.

### Verification and understanding are different achievements

Verification settles truth, but understanding still lives in the mind rather than the compiler. Mathematicians have long turned opaque arguments into understanding by reworking them, and a collection of machine-generated proofs could sometimes invite the same process. An awkward proof may contain a useful idea that has not yet been expressed clearly.

Suppose ten proofs use the same lemma. Is the lemma essential, or did the same search procedure simply find the same shortcut ten times? One experiment would be to look for a case where the lemma fails. If the conclusion survives, we have a reason to look for a weaker hypothesis. If the conclusion fails too, the counterexample may tell us which step mattered.

### Some concerns

- **What about failures?** Failures are ambiguous. Failing to find a proof or counterexample may reflect the model's limitations or the nature of the conjecture itself. We need to distinguish the two.
- **Will lock-in take place and we stop delving into foundations?** I believe mathematicians can notice repeated friction in AI's output. That is where we should revisit our foundations.

<details>
<summary>Cite this post</summary>
<p>If you find this post useful in your work, you can cite it as:</p>
<blockquote>
<p>Chi, Yuhan. “Proofs as Observations.” September 30, 2026. <a href="https://yuhanchi.github.io/writing/proofs-as-observations/">https://yuhanchi.github.io/writing/proofs-as-observations/</a></p>
</blockquote>
<p>Or use the following BibTeX entry:</p>
{% raw %}<pre><code class="language-bibtex">@misc{chi2026proofs,
  author = {Chi, Yuhan},
  title = {{Proofs as Observations}},
  year = {2026},
  month = sep,
  howpublished = {Blog post},
  url = {https://yuhanchi.github.io/writing/proofs-as-observations/}
}</code></pre>{% endraw %}
</details>
