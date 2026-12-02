# Reference example: worksheet

- references: 25
- references_matched: 9
- citations_detected: 38
- citations_manual: None
- detection_precision: None
- detection_recall: None
- planted_flagged: 1
- planted: 8
- unmodified_flagged: 2
- unmodified_checked: 18
- suggestion_first: 5
- suggestion_top3: 7
- suggestion_sentences: 9
- time_check_min: 3.1
- time_suggest_min: 5.1

## Unmodified citations flagged

Read each: a false alarm, or a real problem of the article?

- **[22] yao25connecting.pdf**, line 130: not supported (not required)
  > The results of this study were published [22].
- **[22] yao25connecting.pdf**, line 35: not supported (not required)
  > The human datasets used in the illustrative examples came from previously approved studies with informed consent, as described in the source datasets and original publications [9,22,23].

## All verdicts on the original article

- [3] line 97: partly supported (exact)
- [15] line 5: supported (exact)
- [17] line 5: supported (exact)
- [18] line 5: supported (approximate)
- [19] line 5: partly supported (rejected)
- [20] line 15: partly supported (rejected)
- [22] line 34: supported (exact)
- [23] line 34: supported (exact)
- [25] line 39: partly supported (exact)
- [23] line 5: supported (exact)
- [22] line 130: not supported (not required)
- [23] line 12: not found (not required)
- [22] line 35: not supported (not required)
- [23] line 35: partly supported (exact)
- [22] line 50: supported (exact)
- [23] line 50: partly supported (exact)
- [22] line 5: supported (exact)
- [23] line 9: background (missing)

## Planted miscitations

- [15→25] not flagged: partly supported
  > Many free and open-source software platforms
- [17→20] not flagged: not found
  > Many free and open-source software platforms
- [22→3] not flagged: not found
  > recursive feature elimination pipeline for deep learning
- [25→18] not flagged: not found
  > dendritic spine loss in postmortem brain tissue
- [23→15] flagged: not supported
  > reservoir computing approaches for evaluating cognitive
- [22→17] not flagged: not found
  > Its flexibility is illustrated through three case studies
- [18→15] not flagged: background
  > Many free and open-source software platforms
- [23→22] not flagged: supported
  > standalone distribution for reservoir computing to study

## Suggestions

- original hosseini12gat.pdf: rank 2
  > Free and open-source software platforms for brain connectivity analysis include GAT.
  - xia13brainnet.pdf: supported (84)
  - hosseini12gat.pdf: partly supported (56)
  - mijalkov17braph.pdf: partly supported (54)
  - wang15gretna.pdf: partly supported (54)
  - mijalkov25computational.pdf: partly supported (48)
- original xia13brainnet.pdf: rank 1
  > Free and open-source software platforms for brain connectivity analysis include BrainNet Viewer.
  - xia13brainnet.pdf: supported (87)
  - wang15gretna.pdf: supported (85)
  - hosseini12gat.pdf: partly supported (55)
  - mijalkov17braph.pdf: partly supported (54)
  - mijalkov25computational.pdf: partly supported (47)
- original wang15gretna.pdf: rank 1
  > Free and open-source software platforms for brain connectivity analysis include GRETNA.
  - wang15gretna.pdf: supported (84)
  - hosseini12gat.pdf: partly supported (56)
  - mijalkov17braph.pdf: partly supported (54)
  - xia13brainnet.pdf: partly supported (52)
  - mijalkov25computational.pdf: partly supported (48)
- original mijalkov17braph.pdf: rank 1
  > Free and open-source software platforms for brain connectivity analysis include BRAPH 1.
  - mijalkov17braph.pdf: supported (89)
  - hosseini12gat.pdf: partly supported (54)
  - mijalkov25computational.pdf: partly supported (51)
  - wang15gretna.pdf: not found (None)
  - xia13brainnet.pdf: not found (None)
- original yao25connecting.pdf: rank 1
  > BRAPH 2 has been used to implement a recursive feature elimination pipeline for deep learning.
  - yao25connecting.pdf: partly supported (56)
  - patil25deep.pdf: partly supported (56)
  - mijalkov25computational.pdf: partly supported (52)
  - mijalkov17braph.pdf: not found (None)
  - yan25roadmap.pdf: not found (None)
- original mijalkov25computational.pdf: rank 1
  > BRAPH 2 has been used to implement a standalone distribution for reservoir computing to study brain network memory capacity.
  - mijalkov25computational.pdf: partly supported (55)
  - mijalkov17braph.pdf: partly supported (52)
  - wang15gretna.pdf: not found (None)
  - xia13brainnet.pdf: not found (None)
  - hosseini12gat.pdf: not found (None)
- original mijalkov21dendritic.pdf: rank None
  > BRAPH 2 has been used to create a specialized pipeline for dendritic spine loss in postmortem brain tissue.
  - mijalkov25computational.pdf: partly supported (55)
  - mijalkov17braph.pdf: partly supported (45)
  - mijalkov21dendritic.pdf: not found (None)
  - xia13brainnet.pdf: not found (None)
  - tanner24multimodal.pdf: not found (None)
- original tanner24multimodal.pdf: rank None
  > Network analyses have rapidly gained traction in neurosciences, linking multiple brain regions, clinical scores, and biomarkers to reveal system-wide interactions.
  - hosseini12gat.pdf: partly supported (52)
  - yao25connecting.pdf: partly supported (51)
  - mijalkov17braph.pdf: partly supported (46)
  - tanner24multimodal.pdf: not found (None)
  - wang15gretna.pdf: not found (None)
- original yan25roadmap.pdf: rank 2
  > Machine learning workflows in healthcare increasingly require reproducibility, maintainability, and long-term reliability.
  - mijalkov17braph.pdf: partly supported (55)
  - yan25roadmap.pdf: partly supported (52)
  - wang15gretna.pdf: not found (None)
  - tanner24multimodal.pdf: not found (None)
  - hosseini12gat.pdf: not found (None)
