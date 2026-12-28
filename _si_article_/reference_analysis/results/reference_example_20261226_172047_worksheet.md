# Reference example: worksheet

- references: 25
- references_matched: 9
- citations_detected: 38
- citations_manual: None
- detection_precision: None
- detection_recall: None
- planted_flagged: 6
- planted: 8
- unmodified_flagged: 3
- unmodified_checked: 18
- suggestion_first: 12
- suggestion_top3: 13
- suggestion_sentences: 13
- suggestion_groups: {'tools': {'sentences': 4, 'first': 3, 'first_tied': 0, 'top3': 4, 'suggested': 4}, 'uses': {'sentences': 4, 'first': 4, 'first_tied': 0, 'top3': 4, 'suggested': 4}, 'results': {'sentences': 5, 'first': 5, 'first_tied': 0, 'top3': 5, 'suggested': 5}, 'background': {'sentences': 2, 'first': 2, 'first_tied': 0, 'top3': 2, 'suggested': 2}}
- time_check_min: 3.3
- time_suggest_min: 7.9

## Unmodified citations flagged

Read each: a false alarm, or a real problem of the article?

- **[22] yao25connecting.pdf**, line 130: not supported (not required)
  > The results of this study were published [22].
- **[23] mijalkov25computational.pdf**, line 148: not supported (not required)
  > The results of this study were recently published [23].
- **[22] yao25connecting.pdf**, line 35: not supported (not required)
  > The human datasets used in the illustrative examples came from previously approved studies with informed consent, as described in the source datasets and original publications [9,22,23].

## All verdicts on the original article

- [3] line 97: partly supported (exact)
- [15] line 5: partly supported (approximate)
- [17] line 5: supported (exact)
- [18] line 5: supported (approximate)
- [19] line 5: supported (rejected)
- [20] line 15: partly supported (rejected)
- [22] line 34: supported (approximate)
- [23] line 34: supported (approximate)
- [25] line 39: supported (exact)
- [23] line 5: supported (rejected)
- [22] line 130: not supported (not required)
- [23] line 148: not supported (not required)
- [22] line 35: not supported (not required)
- [23] line 35: supported (exact)
- [22] line 50: supported (exact)
- [23] line 50: partly supported (exact)
- [22] line 5: supported (exact)
- [23] line 9: supported (rejected)

## Planted miscitations

- [15→25] flagged: not found
  > Many free and open-source software platforms
- [17→20] flagged: not found
  > Many free and open-source software platforms
- [22→3] flagged: not found
  > recursive feature elimination pipeline for deep learning
- [25→18] flagged: not found
  > dendritic spine loss in postmortem brain tissue
- [23→15] flagged: not supported
  > reservoir computing approaches for evaluating cognitive
- [22→17] flagged: not found
  > Its flexibility is illustrated through three case studies
- [18→15] not flagged: partly supported
  > Many free and open-source software platforms
- [23→22] not flagged: supported
  > standalone distribution for reservoir computing to study

## Suggestions

- tools: expected hosseini12gat.pdf: rank 2
  > GAT is an open-source toolbox for graph-theoretical analysis of between-group differences in brain networks.
  - xia13brainnet.pdf: supported (97)
  - hosseini12gat.pdf: supported (88)
  - mijalkov17braph.pdf: partly supported (63)
  - wang15gretna.pdf: partly supported (60)
  - mijalkov21dendritic.pdf: not found (None)
- tools: expected xia13brainnet.pdf: rank 1
  > BrainNet Viewer is a tool for visualizing brain connectomes.
  - xia13brainnet.pdf: supported (93)
  - wang15gretna.pdf: supported (90)
  - hosseini12gat.pdf: partly supported (57)
  - mijalkov17braph.pdf: partly supported (53)
  - mijalkov25computational.pdf: not found (None)
- tools: expected wang15gretna.pdf: rank 1
  > GRETNA is an open-source toolbox with a graphical user interface for imaging connectomics.
  - wang15gretna.pdf: supported (93)
  - mijalkov17braph.pdf: supported (89)
  - hosseini12gat.pdf: partly supported (61)
  - xia13brainnet.pdf: partly supported (59)
  - yao25connecting.pdf: not found (None)
- tools: expected mijalkov17braph.pdf: rank 1
  > BRAPH is an object-oriented software for graph-theory analysis of brain connectivity with a graphical user interface.
  - mijalkov17braph.pdf: supported (95)
  - xia13brainnet.pdf: supported (87)
  - hosseini12gat.pdf: partly supported (60)
  - wang15gretna.pdf: partly supported (55)
  - mijalkov25computational.pdf: partly supported (55)
- uses: expected yao25connecting.pdf: rank 1
  > Recursive feature elimination with deep learning has been used to classify schizophrenia from brain connectivity.
  - yao25connecting.pdf: partly supported (54)
  - xia13brainnet.pdf: partly supported (48)
  - mijalkov17braph.pdf: not found (None)
  - wang15gretna.pdf: not found (None)
  - mijalkov25computational.pdf: not found (None)
- uses: expected mijalkov25computational.pdf: rank 1
  > Reservoir computing has been used to measure the memory capacity of brain networks in cognitive decline.
  - mijalkov25computational.pdf: supported (88)
  - xia13brainnet.pdf: partly supported (50)
  - mijalkov17braph.pdf: not found (None)
  - mijalkov21dendritic.pdf: not found (None)
  - wang15gretna.pdf: not found (None)
- uses: expected mijalkov21dendritic.pdf: rank 1
  > Dendritic spine organization has been compared between neurons with and without tau pathology in postmortem brain tissue.
  - mijalkov21dendritic.pdf: supported (88)
  - mijalkov17braph.pdf: partly supported (50)
  - yao25connecting.pdf: not found (None)
  - xia13brainnet.pdf: not found (None)
  - wang15gretna.pdf: not found (None)
- uses: expected yan25roadmap.pdf: rank 1
  > Deploying machine learning in healthcare requires monitoring models after deployment.
  - yan25roadmap.pdf: partly supported (52)
  - patil25deep.pdf: not found (None)
  - mijalkov25computational.pdf: not found (None)
  - tanner24multimodal.pdf: not found (None)
  - mijalkov17braph.pdf: not found (None)
- results: expected mijalkov21dendritic.pdf: rank 1
  > Tau pathology causes dendritic spines to be lost in clusters rather than at random locations.
  - mijalkov21dendritic.pdf: supported (93)
  - yao25connecting.pdf: not found (None)
  - mijalkov17braph.pdf: not found (None)
  - tanner24multimodal.pdf: not found (None)
  - patil25deep.pdf: not found (None)
- results: expected mijalkov25computational.pdf: rank 1
  > The memory capacity of brain-network reservoirs is a robust marker of aging and is associated with cognitive performance.
  - mijalkov25computational.pdf: supported (95)
  - xia13brainnet.pdf: partly supported (52)
  - hosseini12gat.pdf: not supported (None)
  - wang15gretna.pdf: not supported (None)
  - mijalkov17braph.pdf: not found (None)
- results: expected yao25connecting.pdf: rank 1
  > Subregions of the hippocampus and amygdala show the strongest enrichment of genetic risk for schizophrenia.
  - yao25connecting.pdf: supported (89)
  - xia13brainnet.pdf: partly supported (44)
  - mijalkov25computational.pdf: not supported (None)
  - mijalkov17braph.pdf: not found (None)
  - mijalkov21dendritic.pdf: not found (None)
- results: expected hosseini12gat.pdf: rank 1
  > Survivors of acute lymphoblastic leukemia show altered small-world organization of structural brain networks.
  - hosseini12gat.pdf: supported (90)
  - xia13brainnet.pdf: partly supported (60)
  - tanner24multimodal.pdf: partly supported (53)
  - wang15gretna.pdf: partly supported (52)
  - mijalkov17braph.pdf: not found (None)
- results: expected tanner24multimodal.pdf: rank 1
  > Directed and signed edge weights estimated from multimodal data are subject-specific and highly reliable.
  - tanner24multimodal.pdf: supported (91)
  - yao25connecting.pdf: not supported (None)
  - mijalkov17braph.pdf: not found (None)
  - wang15gretna.pdf: not found (None)
  - hosseini12gat.pdf: not found (None)
- background: expected tanner24multimodal.pdf, hosseini12gat.pdf, wang15gretna.pdf, xia13brainnet.pdf, mijalkov17braph.pdf, yao25connecting.pdf, mijalkov25computational.pdf: rank 1
  > Network analyses have rapidly gained traction in neuroscience, linking brain regions, clinical scores, and biomarkers.
  - tanner24multimodal.pdf: partly supported (55)
  - hosseini12gat.pdf: partly supported (53)
  - mijalkov17braph.pdf: partly supported (52)
  - wang15gretna.pdf: partly supported (52)
  - yao25connecting.pdf: partly supported (45)
- background: expected mijalkov17braph.pdf, yan25roadmap.pdf, tanner24multimodal.pdf: rank 1
  > Reproducibility of analysis workflows is an increasingly important concern.
  - yan25roadmap.pdf: supported (83)
  - mijalkov17braph.pdf: partly supported (60)
  - mijalkov25computational.pdf: partly supported (53)
  - hosseini12gat.pdf: background (13)
  - wang15gretna.pdf: not found (None)
