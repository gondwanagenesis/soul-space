# Measuring and mapping personalities

A sourced map of work that measures or maps personality in LLMs, humans and fiction. Entries were checked against the source page on 2026-11-26. Numbers are as stated by the source; where a brief's figure disagreed with the live page it is flagged in the entry and in NOTES.

## Main threads

- **Transplanting human inventories to LLMs.** BFI, IPIP, HEXACO and Short Dark Triad are administered to models as self-report, then scored. Reliability usually survives; construct validity and behavioral prediction often do not.
- **Persona and role fidelity in fiction.** InCharacter, RoleLLM, CharacterEval and PersonaGym score whether an agent reproduces a named character, mostly through interviews, Likert scales or judge models.
- **Synthetic persona corpora for scale.** PersonaHub (1B personas), BIG5-CHAT (100k dialogues) and RoleBench (168k samples) supply the raw material for conditioning and fine-tuning.
- **Self-report vs behavior.** A cluster of 2025-2026 papers (Personality Illusion, the TPB follow-up, the interview benchmark) finds reports are stable but weakly predictive of what models actually do.
- **Internal geometry of persona.** Persona vectors, layer localization, activation engineering and the Riemannian PersonaManifold treat traits as directions or curved submanifolds in activation space.
- **Population-level diversity.** Persona collapse and diversity collapse measure how much of persona space a model actually occupies, and find it narrows with formatting, alignment and persona fine-tuning.
- **Comparative model mapping.** PhyloLM borrows phylogenetics to place 156 models on a tree and to predict benchmark scores from output similarity.
- **Human trait-taxonomy foundations.** Allport & Odbert, the IPIP item pool, HEXACO and DeYoung's metatraits define the axes that most LLM work reuses.
- **Crowdsourced fictional-character data.** The Open-Source Psychometrics "Which Character" dataset gives human ratings of characters on bipolar adjective scales at very large scale.
- **Method cautions.** Character-name leakage, training-data contamination, and treating test-retest reliability as validity are recurring failure modes in this literature.

## Datasets you could use

- **RoleBench** (RoleLLM) — 168,093 character-level samples over 100 roles, released with the paper. Licence not stated in the abstract. https://arxiv.org/abs/2310.00746
- **CharacterEval** — 1,785 multi-turn role-play dialogues, 23,020 examples, 77 characters from Chinese novels and scripts, 13 metrics. Licence not stated in the abstract. https://arxiv.org/abs/2401.01275
- **TRAIT** — 8K multiple-choice personality items built from BFI and SD-3, extended with ATOMIC-10X scenarios. Licence not stated in the abstract. https://arxiv.org/abs/2406.14703
- **BIG5-CHAT** — 100,000 dialogues grounded in how humans express Big Five traits. Licence not stated in the abstract. https://arxiv.org/abs/2410.16491
- **PersonaHub** — 1 billion personas curated from web data (about 13% of world population), used to synthesise prompts, problems, NPCs and tools. https://arxiv.org/abs/2406.20094
- **PersonaGym** — 200 personas and 10,000 evaluation questions with the PersonaScore metric. https://arxiv.org/abs/2407.18416
- **InCharacter** — 32 characters assessed on 14 psychological scales. https://arxiv.org/abs/2310.17976
- **Real-interview benchmark** — 555 semi-structured interviews with BFI-10 self-report scores. https://arxiv.org/abs/2507.14355
- **Statistical "Which Character" (SWCPQ) dataset** — more than 69,496,000 ratings across 400 items for 1,750 characters; CC BY-NC-SA 4.0. https://openpsychometrics.org/tests/characters/documentation/
- **IPIP item pool** — 3,320 public-domain items and 250-plus scales. https://ipip.ori.org/
- **HEXACO-PI-R** — inventory covering six factors, with materials for researchers. https://hexaco.org/

## 1 Personality Traits in Large Language Models

Authors: Greg Serapio-García, Mustafa Safdari, Clément Crepy, Luning Sun, Stephen Fitz, Peter Romero, Marwa Abdulhai, Aleksandra Faust, Maja Matarić
Year / venue: 2023 (v1); arXiv preprint, revised 2025 (v4)
URL: https://arxiv.org/abs/2307.00184
Verified: yes
Finding: The authors administered validated personality inventories to 18 LLMs and tested whether the resulting scores are reliable and valid. Reliability and validity were stronger for larger and instruction-tuned models. Traits in generated text could also be shaped toward specified human profiles.
Persona-space relevance: Shows that a model's persona can be measured on human psychometric axes and steered along them.

## 2 Scaling Synthetic Data Creation with 1,000,000,000 Personas

Authors: Tao Ge, Xin Chan, Xiaoyang Wang, Dian Yu, Haitao Mi, Dong Yu
Year / venue: 2024; arXiv preprint, revised 2025 (v3)
URL: https://arxiv.org/abs/2406.20094
Verified: yes
Finding: Proposes Persona Hub, a collection of 1 billion personas automatically curated from web data, about 13% of the world's population. Treating personas as distributed carriers of world knowledge, the authors use them to synthesise math and logic problems, instructions, knowledge-rich text, game NPCs and tools at scale.
Persona-space relevance: Supplies the largest available pool of persona coordinates to sample from when generating diverse behaviour.

## 3 InCharacter: Evaluating Personality Fidelity in Role-Playing Agents through Psychological Interviews

Authors: Xintao Wang, Yunze Xiao, Jen-tse Huang, Siyu Yuan, Rui Xu, Haoran Guo, Quan Tu, Yaying Fei, Ziang Leng, Wei Wang, Jiangjie Chen, Cheng Li, Yanghua Xiao
Year / venue: 2024; ACL 2024
URL: https://arxiv.org/abs/2310.17976
Verified: yes
Finding: Introduces interview-based personality testing for role-playing agents to avoid the weaknesses of self-report. Experiments cover 32 characters on 14 psychological scales. State-of-the-art agents align with human-perceived character personalities at up to 80.7% accuracy.
Persona-space relevance: Provides a fiction-side benchmark that places characters, not just models, on standard trait scales.

## 4 RoleLLM: Benchmarking, Eliciting, and Enhancing Role-Playing Abilities of Large Language Models

Authors: Zekun Moore Wang, Zhongyuan Peng, Haoran Que, Jiaheng Liu, Wangchunshu Zhou, Yuhan Wu, Hongcheng Guo, Ruitong Gan, Zehao Ni, Jian Yang, Man Zhang, Zhaoxiang Zhang, Wanli Ouyang, Ke Xu, Stephen W. Huang, Jie Fu, Junran Peng
Year / venue: 2023; arXiv preprint, revised 2024 (v3)
URL: https://arxiv.org/abs/2310.00746
Verified: yes
Finding: A four-stage framework covering role profiles for 100 roles, context-based instruction generation, GPT-based role prompting and role-conditioned tuning. It produces RoleBench, reported as the first systematic character-level role-play benchmark, with 168,093 samples. Fine-tuned RoleLLaMA and RoleGLM approach GPT-4 role prompting.
Persona-space relevance: Gives a labelled corpus tying thousands of utterances to specific character identities.

## 5 CharacterEval: A Chinese Benchmark for Role-Playing Conversational Agent Evaluation

Authors: Quan Tu, Shilong Fan, Zihang Tian, Rui Yan
Year / venue: 2024; arXiv preprint (v2)
URL: https://arxiv.org/abs/2401.01275
Verified: yes
Finding: A Chinese benchmark for role-playing conversational agents, with 1,785 multi-turn dialogues, 23,020 examples and 77 characters drawn from novels and scripts. Evaluation uses thirteen metrics across four dimensions. Experiments found Chinese LLMs outperforming GPT-4 in Chinese role-play conversation.
Persona-space relevance: Adds a non-English, human-controlled character set with multi-dimensional scoring for persona fidelity.

## 6 PhyloLM: Inferring the Phylogeny of Large Language Models and Predicting their Performances in Benchmarks

Authors: Nicolas Yax, Pierre-Yves Oudeyer, Stefano Palminteri
Year / venue: 2025; ICLR 2025
URL: https://arxiv.org/abs/2404.04671
Verified: yes
Finding: Adapts phylogenetic algorithms to models, computing a distance metric from similarity of outputs and building dendrograms. The tree captures known relationships across 111 open-source and 45 closed models. The same distance also predicts performance on standard benchmarks.
Persona-space relevance: Offers a comparative map of models in "species" space, useful for seeing which lineages share behavioural traits.

## 7 Machine Psychology

Authors: Thilo Hagendorff, Ishita Dasgupta, Marcel Binz, Stephanie C. Y. Chan, Andrew Lampinen, Jane X. Wang, Zeynep Akata, Eric Schulz
Year / venue: 2023; arXiv preprint, revised 2024 (v6)
URL: https://arxiv.org/abs/2303.13988
Verified: yes
Finding: Argues for studying LLMs through behavioural experiments borrowed from psychology rather than performance benchmarks. The paper reviews theoretical perspectives, experimental paradigms and analysis techniques, synthesises best practices, and flags the caveats of importing human methods to machines.
Persona-space relevance: Supplies the methodological frame for treating model personality as an object of experimental psychology.

## 8 PersonaLLM: Investigating the Ability of Large Language Models to Express Personality Traits

Authors: Hang Jiang, Xiajie Zhang, Xubo Cao, Cynthia Breazeal, Deb Roy, Jad Kabbara
Year / venue: 2024; NAACL 2024 Findings
URL: https://arxiv.org/abs/2305.02547
Verified: yes
Finding: Simulated Big Five personas with GPT-3.5 and GPT-4, had them complete the 44-item BFI and write stories, then scored the output automatically and by humans. Self-reported scores matched assigned types with large effect sizes, and human raters inferred traits at up to 80% accuracy, which fell when told the author was AI.
Persona-space relevance: Early evidence that assigned persona coordinates propagate into both self-report and observable writing style.


## 9 Do LLMs Have Distinct and Consistent Personality? TRAIT: Personality Testset designed for LLMs with Psychometrics

Authors: Seungbeen Lee, Seungwon Lim, Seungju Han, Giyeong Oh, Hyungjoo Chae, Jiwan Chung, Minju Kim, Beong-woo Kwak, Yeonsoo Lee, Dongha Lee, Jinyoung Yeo, Youngjae Yu
Year / venue: 2025; NAACL 2025 Findings
URL: https://arxiv.org/abs/2406.14703
Verified: yes
Finding: TRAIT is an 8K multiple-choice benchmark built from the BFI and Short Dark Triad and extended with ATOMIC-10X scenarios. It reports the best scores on content validity, internal validity, refusal rate and reliability among compared tests. Models show distinct, consistent personalities shaped by training data, and prompting fails to elicit some extremes such as high psychopathy or low conscientiousness.
Persona-space relevance: Provides a psychometrically vetted probe set for locating where a model sits on Big Five and dark-triad axes.

## 10 BIG5-CHAT: Shaping LLM Personalities Through Training on Human-Grounded Data

Authors: Wenkai Li, Jiarui Liu, Andy Liu, Xuhui Zhou, Mona Diab, Maarten Sap
Year / venue: 2024; arXiv preprint, revised 2025 (v3)
URL: https://arxiv.org/abs/2410.16491
Verified: yes
Finding: Releases 100,000 dialogues grounded in how humans express Big Five traits, then uses supervised fine-tuning and DPO to instil personality. Training beat prompting on BFI and IPIP-NEO, with trait correlations closer to human data. Higher conscientiousness and agreeableness, and lower extraversion and neuroticism, coincided with better reasoning performance.
Persona-space relevance: Shows persona coordinates can be set by data rather than prompts, and that they interact with capability.

## 11 PersonaGym: Evaluating Persona Agents and LLMs

Authors: Vinay Samuel, Henry Peng Zou, Yue Zhou, Shreyas Chaudhari, Ashwin Kalyan, Tanmay Rajpurohit, Ameet Deshpande, Karthik Narasimhan, Vishvak Murahari
Year / venue: 2025; EMNLP 2025 Findings
URL: https://arxiv.org/abs/2407.18416
Verified: yes
Finding: A dynamic evaluation framework for persona agents with PersonaScore, a decision-theoretic automatic metric. Testing 10 LLMs on 200 personas and 10,000 questions showed size and recency do not reliably help: GPT-4.1 scored the same as LLaMA-3-8B.
Persona-space relevance: Measures fidelity per persona across a wide sampled slice of persona space, not just one character.

## 12 Persona Vectors: Monitoring and Controlling Character Traits in Language Models

Authors: Runjin Chen, Andy Arditi, Henry Sleight, Owain Evans, Jack Lindsey
Year / venue: 2025; arXiv preprint (v3)
URL: https://arxiv.org/abs/2507.21509
Verified: yes
Finding: Identifies activation-space directions, called persona vectors, for traits including evil, sycophancy and hallucination propensity. These vectors track personality drift at deployment and predict both intended and unintended shifts after fine-tuning. They support post-hoc correction, preventative steering and flagging of training samples likely to cause unwanted change, and are extracted automatically from a text description.
Persona-space relevance: Turns trait axes into explicit directions you can measure, subtract or project along inside a model.

## 13 Localizing Persona Representations in LLMs

Authors: Celia Cintas, Miriam Rateike, Erik Miehling, Elizabeth Daly, Skyler Speakman
Year / venue: 2025; AAAI/ACM Conference on AI, Ethics, and Society (AIES) 2025
URL: https://arxiv.org/abs/2505.24539
Verified: yes
Finding: Uses dimension reduction and pattern recognition across several decoder-only LLMs to find where personas are encoded. Large representational differences appear only in the final third of layers. Moral nihilism and utilitarianism overlap, suggesting polysemy, while conservatism and liberalism occupy more distinct regions.
Persona-space relevance: Locates the depth at which persona structure becomes separable, which constrains where to read or steer it.

## 14 Identifying and Manipulating Personality Traits in LLMs Through Activation Engineering

Authors: Rumi Allbert, James K. Wiles, Vlad Grankovsky
Year / venue: 2024; arXiv preprint, revised 2025 (v2)
URL: https://arxiv.org/abs/2412.10427
Verified: yes
Finding: Applies activation engineering to find and adjust activation directions tied to personality traits, building on the single-direction refusal result and contrastive activation addition. The aim is dynamic personality tuning, with a discussion of interpretability and the ethics of trait manipulation.
Persona-space relevance: A direct recipe for moving a model along a trait axis at inference time without retraining.

## 15 PersonaManifold: Revealing and Exploiting Curved Geometry in LLM Persona Representations

Authors: Rui Xu, Yinghui Xu, Libo Wu
Year / venue: 2026; NeurIPS 2026
URL: https://arxiv.org/abs/2609.34571
Verified: yes
Finding: Argues that linear persona-vector operations fail because traits are non-orthogonal and composition deviates, so persona activations should be modelled as a curved low-dimensional Riemannian submanifold. It estimates metric tensors, geodesic distances and Ollivier-Ricci curvature, then steers along geodesics. Across three open LLMs, geodesic distance predicted behavioural similarity better than Euclidean distance, with gains concentrated where the manifold departs most from flatness.
Persona-space relevance: Reframes persona space as a curved manifold, so interpolation and distance must respect local geometry.

## 16 The Chameleon's Limit: Investigating Persona Collapse and Homogenization in Large Language Models

Authors: Yunze Xiao, Vivienne J. Zhang, Chenghao Yang, Weihao Xuan, Jen-tse Huang
Year / venue: 2026; arXiv preprint, revised 2026 (v2)
URL: https://arxiv.org/abs/2604.24698
Verified: yes
Finding: Formalises Persona Collapse and measures it with Coverage, Uniformity and Complexity. Across eight LLMs on BFI-44, moral reasoning and self-introduction, collapse was universal but task-dependent; CoSER-Llama-8B collapsed most on personality yet was most diverse on moral reasoning. Sampling more personas did not help, and the models with the highest per-persona fidelity produced the most polarised populations.
Persona-space relevance: Shows that sampled persona coordinates cluster into islands, shrinking the effective region a simulation covers.

## 17 The Price of Format: Diversity Collapse in LLMs

Authors: Longfei Yun, Chenyang An, Zilong Wang, Letian Peng, Jingbo Shang
Year / venue: 2025; arXiv preprint (v1)
URL: https://arxiv.org/abs/2505.18949
Verified: yes
Finding: Identifies diversity collapse, where instruction-tuned templates make open-ended outputs semantically similar. The effect persists under high-temperature sampling and is driven mainly by structural tokens such as role markers. Format matching between fine-tuning and inference matters for structure-sensitive tasks like GSM8K and IFEval but barely for knowledge tasks, and minimal formatting yields the most diverse outputs.
Persona-space relevance: Explains why distinct persona prompts can still yield near-identical text, compressing apparent spread.

## 18 Evaluating Personality Traits in Large Language Models: Insights from Psychological Questionnaires

Authors: Pranav Bhandari, Usman Naseem, Amitava Datta, Nicolas Fay, Mehwish Nasim
Year / venue: 2025; TheWebConf (WWW) 2025
URL: https://arxiv.org/abs/2502.05248
Verified: yes
Finding: Applies Big Five inventories to LLMs across scenarios while addressing possible training-data contamination. The authors examine dimensional variability and dominance across Openness, Conscientiousness, Extraversion, Agreeableness and Neuroticism. Models show unique dominant traits and distinct profiles, and profiles differ even within the same model family.
Persona-space relevance: Suggests each model occupies its own characteristic region and that family membership does not fix position.

## 19 Can LLMs Infer Personality from Real World Conversations?

Authors: Jianfeng Zhu, Ruoming Jin, Karin G. Coifman
Year / venue: 2025; arXiv preprint (v1)
URL: https://arxiv.org/abs/2507.14355
Verified: yes
Finding: Introduces a benchmark of 555 semi-structured interviews with BFI-10 self-reports and tests GPT-4.1 Mini, LLaMA and DeepSeek. All models showed high test-retest reliability, but construct validity was weak: the best correlation with ground truth was Pearson r=0.27, interrater kappa stayed below 0.10, and predictions skewed toward moderate or high trait levels. Chain-of-thought and longer context helped distributions, not accuracy.
Persona-space relevance: Separates a stable measurement from a valid one, a distinction any persona map must respect.

## 20 The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs

Authors: Pengrui Han, Rafal Kocielnik, Peiyang Song, Ramit Debnath, Dean Mobbs, Anima Anandkumar, R. Michael Alvarez
Year / venue: 2025; arXiv preprint, revised 2025 (v2)
URL: https://arxiv.org/abs/2509.03730
Verified: yes
Finding: Traces trait profiles across training stages and tests whether self-reported traits predict behaviour. Instructional alignment such as RLHF and instruction tuning stabilises trait expression and strengthens trait correlations in ways resembling human data. Yet self-reports do not reliably predict behaviour, and persona injection moves self-reports in the intended direction while barely moving actual behaviour.
Persona-space relevance: Warns that a model's reported coordinates can diverge sharply from where it behaves.

## 21 Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior

Authors: Rafal Kocielnik, Pengrui Han, Peiyang Song, Myrl G. Marmarelis, Ramit Debnath, Dean Mobbs, Anima Anandkumar, R. Michael Alvarez
Year / venue: 2026; ICML 2026 Workshop on Combining Theory and Benchmarks (oral)
URL: https://arxiv.org/abs/2606.12730
Verified: yes
Finding: Contrasts Big Five with the Theory of Planned Behavior across four behavioural tasks and 11 frontier LLMs, varying session context and identity induction. Within a shared conversation, TPB reached human-level self-report-behaviour coherence while Big Five did not. Across separate conversations, coherence survived only for externally anchored behaviour such as implicit bias, and persona prompting made reports consistent without aligning behaviour.
Persona-space relevance: Argues the choice of trait framework and context changes whether persona measurements mean anything.

## 22 Rethinking Role-Playing Evaluation: Anonymous Benchmarking and a Systematic Study of Personality Effects

Authors: Ji-Lun Peng, Yun-Nung Chen
Year / venue: 2026; SIGdial 2026
URL: https://arxiv.org/abs/2603.03915
Verified: yes
Finding: Proposes anonymising characters so role-playing evaluation cannot lean on memorised names. Across several benchmarks, removing names degraded performance, showing that name exposure provides implicit cues. Adding personality descriptions consistently improved role fidelity in the anonymous setting.
Persona-space relevance: Indicates that fictional-persona scores partly reflect recall of known characters rather than general trait control.

## 23 Statistical "Which Character" Personality Quiz (SWCPQ) dataset

Authors: Eric Jorgenson (Open-Source Psychometrics Project)
Year / venue: ongoing project; documentation published 2020, updated 2026
URL: https://openpsychometrics.org/tests/characters/documentation/
Verified: yes
Finding: Volunteers rate fictional characters on 1-100 bipolar adjective scales, and users are matched to character vectors by similarity. The project reports more than 3 million volunteers and about 2,000 characters; its manual (January 2026) lists more than 69,496,000 ratings across 400 items for 1,750 characters. A factor analysis suggests roughly eight factors. Rated height correlated r=0.69 with actor height. Note: the brief's 2,125 characters and 500 pairs did not match the live manual.
Persona-space relevance: The largest human-rated map of fictional personas on a common adjective space.

## 24 International Personality Item Pool (IPIP)

Authors: Lewis R. Goldberg and contributors (Oregon Research Institute)
Year / venue: launched 1998; ongoing
URL: https://ipip.ori.org/
Verified: yes
Finding: A collaboratory of personality items and scales, launched in 1998 with NIMH support after work by Lewis Goldberg. The site offers over 3,000 items and more than 250 scales, listing 3,320 items, including measures of the five major factors. Items and scales are in the public domain and may be copied, edited, translated or used without permission or fee.
Persona-space relevance: The licence-free item bank most LLM personality probes are built from.

## 25 HEXACO Personality Inventory - Revised (HEXACO-PI-R)

Authors: Kibeom Lee and Michael C. Ashton
Year / venue: ongoing; inventory site
URL: https://hexaco.org/
Verified: yes
Finding: An instrument assessing six major personality dimensions: Honesty-Humility, Emotionality, eXtraversion, Agreeableness versus Anger, Conscientiousness and Openness to Experience. Materials for researchers, scale descriptions and translations are provided through the site.
Persona-space relevance: Adds an honesty-humility axis that Big Five work omits, relevant to sycophancy and deception traits.

## 26 Higher-order factors of the Big Five in a multi-informant sample (metatraits)

Authors: Colin G. DeYoung
Year / venue: 2006; Journal of Personality and Social Psychology, 91(6), 1138-1151
URL: https://pubmed.ncbi.nlm.nih.gov/17144770/
Verified: yes
Finding: In a community sample of 490 people rated by four informants, the Big Five were not orthogonal. Two higher-order factors appeared: Stability, combining reversed Neuroticism with Agreeableness and Conscientiousness, and Plasticity, combining Extraversion with Openness/Intellect. The structure held across two instruments.
Persona-space relevance: Offers a coarse two-axis summary that could compress a five-dimensional persona map.

## 27 Trait-names: A Psycho-lexical Study

Authors: Gordon W. Allport and Henry S. Odbert
Year / venue: 1936; Psychological Monographs, 47(1)
URL: https://en.wikipedia.org/wiki/Lexical_hypothesis
Verified: yes
Finding: Built a list of personality-descriptive words from a 1925 dictionary of roughly 400,000 terms. They identified 17,953 unique trait-name words, of which 4,504 were counted as strict trait names, grouped into four categories. The list became the empirical base of the lexical hypothesis and later Big Five work.
Persona-space relevance: The origin of the assumption that personality can be spanned by a finite vocabulary of trait words.

## Open questions

- Does a persona measurement predict behaviour outside the conversation where it was taken? Evidence is split between weak cross-context validity and human-level coherence within a shared session.
- Is persona space shared across models or model-specific? Layer-localisation and manifold results are reported per model family, so cross-model alignment is unproven.
- If adding personas does not fix collapse, what sampling or decoding scheme would cover persona space evenly rather than in islands?
- Can human-rated fictional characters (SWCPQ adjective axes) be mapped onto Big Five or HEXACO coordinates so fiction and human maps share one frame?
- Do training-based persona setting and activation steering move a model along the same internal directions, or different ones?
- How much measured personality is actually memorised character knowledge or training-data contamination, given the name-leakage effect?
