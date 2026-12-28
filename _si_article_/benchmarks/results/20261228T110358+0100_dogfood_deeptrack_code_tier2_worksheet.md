## D1
**Question:** What does the & operator do between two Feature pipelines in DeepTrack2?

**Answer:**
The & operator between two Feature pipelines in DeepTrack2 is used to stack the two features together. It is a shorthand for chaining with the `Stack` feature, where the expression `feature & other` is equivalent to `feature >> dt.Stack(value=other)`. This method constructs a new `Stack` feature and uses the right-shift operator (`>>`) to chain the current feature into it, resulting in a new feature that contains all elements from both `self` and `other` [1].

**Evidence supplied:**
- [1] deeptrack/features.py:3965-4023 (Feature.__and__)
- [2] deeptrack/features.py:862-864 (Feature)
- [3] .zenodo.json:30-31
- [4] deeptrack/features.py:5536-5575 (Stack)
- [5] deeptrack/features.py:613-616 (Feature.device)
- [6] deeptrack/features.py:4322-4350 (Chain.__init__)
- [7] deeptrack/features.py:6315-6333 (Bind.__init__)
- [8] deeptrack/features.py:4025-4072 (Feature.__rand__)

**Fact checklist:**
- [ ] & is Feature.__and__, shorthand for feature >> dt.Stack(value=other) -- it chains into Stack.
- [ ] Stack concatenates/stacks the two features' outputs (documented example: [1,2,3] & [4,5,6] -> [1,2,3,4,5,6]).
- [ ] A correct answer shouldn't confuse this with Combine, a separate structural feature class.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
& is Feature.__and__, shorthand for chaining into Stack: `feature & other` is exactly `feature >> dt.Stack(value=other)`. It concatenates the two features' outputs (e.g. [1,2,3] & [4,5,6] -> [1,2,3,4,5,6]) -- it's not the same as Combine, a separate structural feature class defined elsewhere in the module.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=32

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D2
**Question:** What does calling .update() on a feature do?

**Answer:**
Calling `.update()` on a feature forces the feature to recompute and return a new value the next time it is evaluated. By default, when a feature is called multiple times, it returns the same value, which is cached. However, calling `.update()` ensures that the next evaluation produces a fresh result [1]. This method does not immediately evaluate the feature but updates its state so that subsequent evaluations will use the updated value [1]. Additionally, the method is deprecated for passing information during updates, and it is recommended to use `Arguments` or call-time overrides instead [2].

**Evidence supplied:**
- [1] deeptrack/features.py:1543-1589 (Feature.update)
- [2] deeptrack/features.py:1586-1615 (Feature.update)
- [3] deeptrack/features.py:5443-5471 (Equals)
- [4] deeptrack/features.py:6364-6409 (BindUpdate)
- [5] deeptrack/features.py:6190-6212 (Slice)
- [6] deeptrack/features.py:1121-1180 (Feature.numpy)
- [7] deeptrack/features.py:6410-6441 (BindUpdate.__init__)
- [8] deeptrack/features.py:1617-1646 (Feature.new)
- [9] deeptrack/backend/array_api_compat_ext/torch/random.py:154-189 (rand)

**Fact checklist:**
- [ ] update() does not itself recompute or return a new value -- it forces the feature to recompute the next time it is evaluated (the next call).
- [ ] By default a feature returns the same cached value on repeated calls; calling .update() is what makes the next evaluation produce a fresh result.
- [ ] Calling .new() is equivalent to calling .update() plus evaluation -- it resets and immediately re-evaluates in one step, unlike .update() alone.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
By default, calling a feature multiple times returns the same cached value. Calling .update() forces the feature to recompute and return a new value the next time it is evaluated -- it doesn't recompute anything itself, it just makes the next call produce a fresh result. Calling .new() is equivalent to calling .update() plus evaluation: it resets and immediately re-evaluates in one step, so you get the new value right away instead of needing a separate call afterward.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=20

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D3
**Question:** What does the Microscope class do?

**Answer:**
The Microscope class simulates the imaging of a sample using an optical system, combining the sample with the optical system to enable the simulation of optical imaging processes [1]. It validates the semantic compatibility between scatterers and optics, interprets volume-based scatterers into scalar fields when needed, delegates numerical propagation to the objective (Optics), and performs detector downscaling according to its physical semantics [1]. The Microscope class acts as a high-level interface for imaging samples using defined optical systems, coordinating the interaction between the sample and the optical system [3]. It generates an image of the sample using the defined optical system by processing the sample through the optical system to produce a simulated image [9]. The Microscope class also ensures that all volume scatterers imaged by a Microscope instance are assumed to share the same contrast mechanism, and it validates input scatterers against the objective's requirements [5].

**Evidence supplied:**
- [1] deeptrack/optical/optics.py:153-187 (Microscope)
- [2] deeptrack/optical/optics.py:1262-1295 (Optics.__call__)
- [3] deeptrack/optical/optics.py:1-31 (optics)
- [4] .zenodo.json:41-42
- [5] deeptrack/optical/optics.py:183-213 (Microscope)
- [6] deeptrack/optical/optics.py:246-248 (Microscope._validate_input)
- [7] deeptrack/optical/optics.py:214-244 (Microscope.__init__)
- [8] deeptrack/optical/optics.py:384-450 (Microscope.get)
- [9] deeptrack/optical/optics.py:274-315 (Microscope.get)
- [10] deeptrack/optical/optics.py:250-256 (Microscope._extract_contrast_volume)
- [11] deeptrack/optical/optics.py:258-272 (Microscope._downscale_image)
- [12] deeptrack/optical/optics.py:3666-3698 (_get_position)
- [13] deeptrack/optical/optics.py:3626-3673 (_get_position)

**Fact checklist:**
- [ ] Microscope combines a sample feature (resolving scatterers) with an Optics objective to simulate imaging -- it is a StructuralFeature composing the two, not doing the physics itself.
- [ ] It validates compatibility between scatterers and optics, and interprets volume-based scatterers into scalar fields when needed.
- [ ] Numerical propagation is delegated to the objective (Optics); Microscope evaluates in an upscaled coordinate system and downscales to detector resolution using the optics' own detector model.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Microscope combines a sample (a feature resolving one or more scatterers to be imaged) with an optical system (an Optics objective) to simulate the imaging process -- it is a StructuralFeature that composes the two rather than doing the physics itself. It validates that the scatterers and the optics are semantically compatible, and interprets volume-based scatterers into scalar fields when needed. The actual numerical propagation is delegated to the objective (Optics); Microscope evaluates the sample in an internally upscaled coordinate system (set by objective.upscale) and then downscales the resulting image to detector resolution using the optics-specific detector model.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=58

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D4
**Question:** What does the Sequence class do?

**Answer:**
The `Sequence` class evaluates a wrapped feature multiple times in succession, producing a sequence of outputs. It propagates sequential context (`sequence_index` and `sequence_length`) to all dependent `SequentialProperty` attributes in the feature graph during evaluation, enabling temporal simulations and animations where feature properties evolve over discrete time steps according to user-defined sampling rules [2]. The wrapped feature can be a single feature or a composed feature graph [2]. The `Sequence` class also ensures that sequential evaluation requires ordered execution by setting `__distributed__` to `False` [2]. The `Sequence` class's `get` method evaluates the wrapped feature `sequence_length` times, collects the outputs, and returns them as a list or a tuple of lists if the wrapped feature returns multiple values [9].

**Evidence supplied:**
- [1] deeptrack/properties.py:972-991 (SequentialProperty.sequence)
- [2] deeptrack/sequences.py:117-152 (Sequence)
- [3] deeptrack/sequences.py:228-259 (Sequence.__init__)
- [4] deeptrack/sequences.py:151-192 (Sequence)
- [5] deeptrack/properties.py:992-1001 (SequentialProperty)
- [6] deeptrack/sequences.py:188-227 (Sequence)
- [7] deeptrack/properties.py:752-785 (SequentialProperty)
- [8] deeptrack/backend/core.py:802-812 (DeepTrackDataDict.keys)
- [9] deeptrack/sequences.py:261-297 (Sequence.get)
- [10] deeptrack/sequences.py:294-325 (Sequence.get)

**Fact checklist:**
- [ ] Sequence evaluates a wrapped feature multiple times in succession (sequence_length times) to produce a sequence of outputs.
- [ ] Before each evaluation, it propagates the sequential context (sequence_index and sequence_length) to all dependent SequentialProperty attributes in the feature graph.
- [ ] This enables temporal simulations and animations where feature properties evolve over discrete time steps according to user-defined sampling rules -- the wrapped feature can be a single feature or a whole composed feature graph.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Sequence evaluates a wrapped feature repeatedly -- sequence_length times in succession -- to produce a sequence of outputs. Before each evaluation it propagates the sequential context (sequence_index and sequence_length) to every dependent SequentialProperty attribute in the feature graph, so those properties can evolve over discrete time steps according to user-defined sampling rules. This is what enables temporal simulations and animations, and the wrapped feature can be a single feature or an entire composed feature graph.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=15

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D5
**Question:** What is the Arguments feature used for?

**Answer:**
The `Arguments` feature is used as a convenience container for pipeline arguments, allowing dynamic control of pipeline behavior by providing a container for arguments that can be modified or overridden at runtime [2]. It is particularly useful when working with parametrized pipelines, such as toggling behaviors based on whether an array is a label or a raw input [2]. The `Arguments` feature enables properties to be dynamically linked to other features, allowing shared configurations across multiple features and enabling dynamic overrides during pipeline execution [1]. The `bind_arguments` method is commonly used in combination with the `Arguments` feature to bind properties of `Arguments` to other features, enabling shared configurations and dynamic overrides [1]. The `get` method of the `Arguments` feature provides a mechanism for overriding arguments dynamically during pipeline execution without modifying the inputs [5].

**Evidence supplied:**
- [1] deeptrack/features.py:1821-1879 (Feature.bind_arguments)
- [2] deeptrack/features.py:5634-5675 (Arguments)
- [3] deeptrack/optical/scatterers.py:402-428 (Scatterer._process_properties)
- [4] deeptrack/features.py:1586-1615 (Feature.update)
- [5] deeptrack/features.py:5737-5761 (Arguments.get)
- [6] deeptrack/features.py:5671-5708 (Arguments)
- [7] tutorials/3-advanced-topics/DTATo90_math.ipynb:1-3
- [8] tests/test_features.py:2001-2042 (TestFeatures.test_Arguments_feature_passing)

**Fact checklist:**
- [ ] Arguments is a Feature that acts as a container for kwargs exposed as pipeline arguments -- these can be modified or overridden at runtime.
- [ ] It is useful for parametrized pipelines, e.g. toggling behavior based on a condition like whether an array is a label or a raw input.
- [ ] get() just passes inputs through unchanged while allowing the exposed properties to be overridden; a pipeline is linked to an Arguments container via bind_arguments().

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Arguments is a convenience Feature that acts as a container for pipeline arguments -- kwargs you expose that can be modified or overridden at runtime. It's particularly useful for parametrized pipelines, such as toggling behavior based on a condition like whether an array is a label or a raw input. Its get() method just passes inputs through unchanged while allowing the exposed properties to be overridden; you attach it to a pipeline with bind_arguments().

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=22

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D6
**Question:** What does calling .torch() on a feature do?

**Answer:**
Calling `.torch()` on a feature sets the backend to PyTorch and prepares the feature for evaluation using the PyTorch backend [2]. It allows the feature to operate on PyTorch tensors and can specify a device (e.g., CPU, CUDA, or MPS) for evaluation [2]. If `recursive` is set to `True`, it also converts all dependent features to use the PyTorch backend [2]. This method is essential for ensuring compatibility with PyTorch when working with features that need to handle tensors [2].

**Evidence supplied:**
- [1] deeptrack/features.py:5443-5471 (Equals)
- [2] deeptrack/features.py:1037-1081 (Feature.torch)
- [3] deeptrack/pytorch/features.py:111-151 (ToTensor.__init__)
- [4] deeptrack/elementwise.py:1993-2029 (Imag._imag_dispatch)
- [5] deeptrack/features.py:7418-7458 (LoadImage)
- [6] deeptrack/pytorch/features.py:81-110 (ToTensor)
- [7] deeptrack/features.py:1080-1119 (Feature.torch)
- [8] deeptrack/features.py:6190-6212 (Slice)

**Fact checklist:**
- [ ] torch() switches the feature's backend to PyTorch, so it can be called on torch tensors instead of NumPy arrays.
- [ ] An optional device argument (e.g. CPU, CUDA, or MPS) moves the feature to that device via .to(device); if not given, the device is left as-is.
- [ ] recursive=True, the default, also converts all dependent features in the pipeline to torch; recursive=False affects only this feature.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Calling .torch() switches a feature's backend to PyTorch so it can be called on torch tensors instead of NumPy arrays. An optional device argument (CPU, CUDA, or MPS) moves the feature to that device via .to(device); if you don't pass one, the device is left as-is. By default (recursive=True) it also converts all of the feature's dependent features to torch; passing recursive=False limits the change to just this feature.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=19

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D7
**Question:** What does the PointParticle scatterer represent, and how does its get() method compute the returned voxel?

**Answer:**
The PointParticle scatterer represents a diffraction-limited point particle, which is a zero-dimensional emitter represented on a discrete voxel grid. For fluorescence imaging, the point particle is a single voxel scaled by the voxel volume to preserve the correct emitted measure under discretization [104].

The get() method of the PointParticle scatterer computes the returned voxel by creating a single voxel mask. It scales this voxel by the voxel volume, ensuring that the discrete source has the correct measure under changes in grid resolution [1]. The method returns a (1, 1, 1) array or tensor representing the point particle, which is a single voxel scaled by the voxel volume [1].

**Evidence supplied:**
- [1] deeptrack/optical/scatterers.py:669-698 (PointParticle.get)
- [2] deeptrack/elementwise.py:331-336 (ElementwiseFeature.get)
- [3] deeptrack/elementwise.py:338-343 (ElementwiseFeature.get)
- [4] deeptrack/elementwise.py:345-379 (ElementwiseFeature.get)
- [5] deeptrack/features.py:5737-5761 (Arguments.get)
- [6] deeptrack/features.py:4695-4738 (ArithmeticOperationFeature.get)
- [7] deeptrack/features.py:7782-7822 (AsType.get)
- [8] deeptrack/features.py:7819-7839 (AsType.get)
- [9] deeptrack/features.py:6335-6358 (Bind.get)
- [10] deeptrack/features.py:6443-6466 (BindUpdate.get)
- [11] deeptrack/features.py:4352-4386 (Chain.get)
- [12] deeptrack/features.py:7922-7964 (ChannelFirst2d.get)
- [13] deeptrack/features.py:7960-7980 (ChannelFirst2d.get)
- [14] deeptrack/features.py:6130-6151 (Combine.get)
- [15] deeptrack/features.py:6787-6826 (ConditionalSetFeature.get)
- [16] deeptrack/features.py:6600-6636 (ConditionalSetProperty.get)
- [17] deeptrack/features.py:4444-4471 (DummyFeature.get)
- [18] deeptrack/features.py:696-730 (Feature.get)
- [19] deeptrack/features.py:6908-6937 (Lambda.get)
- [20] deeptrack/features.py:7550-7578 (LoadImage.get)
- [21] deeptrack/features.py:7577-7612 (LoadImage.get)
- [22] deeptrack/features.py:7607-7651 (LoadImage.get)
- [23] deeptrack/features.py:7647-7695 (LoadImage.get)
- [24] deeptrack/features.py:7689-7718 (LoadImage.get)
- [25] deeptrack/features.py:7026-7053 (Merge.get)
- [26] deeptrack/features.py:8402-8438 (MoveAxis.get)
- [27] deeptrack/features.py:8607-8647 (OneHot.get)
- [28] deeptrack/features.py:7196-7223 (OneOf.get)
- [29] deeptrack/features.py:7364-7391 (OneOfDict.get)
- [30] deeptrack/features.py:5857-5891 (Probability.get)
- [31] deeptrack/features.py:6000-6050 (Repeat.get)
- [32] deeptrack/features.py:6232-6266 (Slice.get)
- [33] deeptrack/features.py:8188-8225 (Squeeze.get)
- [34] deeptrack/features.py:5594-5631 (Stack.get)
- [35] deeptrack/features.py:8084-8118 (Store.get)
- [36] deeptrack/features.py:8741-8779 (TakeProperties.get)
- [37] deeptrack/features.py:8773-8805 (TakeProperties.get)
- [38] deeptrack/features.py:8509-8542 (Transpose.get)
- [39] deeptrack/features.py:8296-8332 (Unsqueeze.get)
- [40] deeptrack/features.py:4567-4596 (Value.get)
- [41] deeptrack/optical/aberrations.py:229-268 (GaussianApodization.get)
- [42] deeptrack/optical/aberrations.py:260-288 (GaussianApodization.get)
- [43] deeptrack/optical/aberrations.py:288-309 (GaussianApodization.get)
- [44] deeptrack/optical/aberrations.py:406-435 (Zernike.get)
- [45] deeptrack/optical/aberrations.py:433-472 (Zernike.get)
- [46] deeptrack/optical/aberrations.py:470-493 (Zernike.get)
- [47] deeptrack/optical/aberrations.py:487-526 (Zernike.get)
- [48] deeptrack/optical/aberrations.py:522-540 (Zernike.get)
- [49] deeptrack/optical/augmentations.py:498-549 (Reuse.get)
- [50] deeptrack/optical/holography.py:292-322 (FourierTransform.get)
- [51] deeptrack/optical/holography.py:468-503 (FourierTransformTransformation.get)
- [52] deeptrack/optical/holography.py:372-403 (InverseFourierTransform.get)
- [53] deeptrack/optical/holography.py:214-243 (Rescale.get)
- [54] deeptrack/optical/math.py:240-269 (Average.get)
- [55] deeptrack/optical/math.py:1154-1191 (Blur.get)
- [56] deeptrack/optical/math.py:1187-1219 (Blur.get)
- [57] deeptrack/optical/math.py:3222-3279 (BlurCV2.get)
- [58] deeptrack/optical/math.py:342-370 (Clip.get)
- [59] deeptrack/optical/math.py:460-505 (NormalizeMinMax.get)
- [60] deeptrack/optical/math.py:500-520 (NormalizeMinMax.get)
- [61] deeptrack/optical/math.py:874-913 (NormalizeQuantile.get)
- [62] deeptrack/optical/math.py:601-647 (NormalizeStandard.get)
- [63] deeptrack/optical/math.py:638-675 (NormalizeStandard.get)
- [64] deeptrack/optical/math.py:1932-1970 (Pool.get)
- [65] deeptrack/optical/math.py:1964-1997 (Pool.get)
- [66] deeptrack/optical/math.py:2942-2979 (Resize.get)
- [67] deeptrack/optical/math.py:2973-3016 (Resize.get)
- [68] deeptrack/optical/noises.py:430-468 (ComplexGaussian.get)
- [69] deeptrack/optical/noises.py:328-363 (Gaussian.get)
- [70] deeptrack/optical/noises.py:549-593 (Poisson.get)
- [71] deeptrack/optical/noises.py:588-617 (Poisson.get)
- [72] deeptrack/optical/optics.py:1917-1946 (Brightfield.get)
- [73] deeptrack/optical/optics.py:1944-1975 (Brightfield.get)
- [74] deeptrack/optical/optics.py:1973-2007 (Brightfield.get)
- [75] deeptrack/optical/optics.py:2004-2041 (Brightfield.get)
- [76] deeptrack/optical/optics.py:2038-2084 (Brightfield.get)
- [77] deeptrack/optical/optics.py:2078-2117 (Brightfield.get)
- [78] deeptrack/optical/optics.py:2112-2136 (Brightfield.get)
- [79] deeptrack/optical/optics.py:2411-2451 (Darkfield.get)
- [80] deeptrack/optical/optics.py:1478-1533 (Fluorescence.get)
- [81] deeptrack/optical/optics.py:2537-2581 (IlluminationGradient.get)
- [82] deeptrack/optical/optics.py:2576-2597 (IlluminationGradient.get)
- [83] deeptrack/optical/optics.py:274-315 (Microscope.get)
- [84] deeptrack/optical/optics.py:313-350 (Microscope.get)
- [85] deeptrack/optical/optics.py:345-388 (Microscope.get)
- [86] deeptrack/optical/optics.py:384-450 (Microscope.get)
- [87] deeptrack/optical/optics.py:2796-2837 (NonOverlapping.get)
- [88] deeptrack/optical/optics.py:2832-2874 (NonOverlapping.get)
- [89] deeptrack/optical/optics.py:3459-3485 (SampleToMasks.get)
- [90] deeptrack/optical/scatterers.py:778-821 (Ellipse.get)
- [91] deeptrack/optical/scatterers.py:817-845 (Ellipse.get)
- [92] deeptrack/optical/scatterers.py:1069-1110 (Ellipsoid.get)
- [93] deeptrack/optical/scatterers.py:1101-1131 (Ellipsoid.get)
- [94] deeptrack/optical/scatterers.py:1131-1148 (Ellipsoid.get)
- [95] deeptrack/optical/scatterers.py:2798-2838 (Incoherent.get)
- [96] deeptrack/optical/scatterers.py:2833-2866 (Incoherent.get)
- [97] deeptrack/optical/scatterers.py:1922-1961 (MieScatterer.get)
- [98] deeptrack/optical/scatterers.py:885-938 (Sphere.get)
- [99] deeptrack/pytorch/features.py:153-189 (ToTensor.get)
- [100] deeptrack/pytorch/features.py:184-242 (ToTensor.get)
- [101] deeptrack/sequences.py:261-297 (Sequence.get)
- [102] deeptrack/sequences.py:294-325 (Sequence.get)
- [103] deeptrack/statistics.py:277-313 (Reducer.get)
- [104] deeptrack/optical/scatterers.py:633-659 (PointParticle)
- [105] deeptrack/optical/scatterers.py:660-667 (PointParticle.__init__)
- [106] deeptrack/optical/scatterers.py:59-89 (scatterers)
- [107] deeptrack/optical/scatterers.py:232-250 (scatterers)
- [108] deeptrack/optical/scatterers.py:251-275 (Scatterer)
- [109] deeptrack/optical/optics.py:95-152 (optics)
- [110] deeptrack/optical/scatterers.py:848-879 (Sphere)
- [111] deeptrack/optical/scatterers.py:2228-2263 (MieScatterer._solve_hybrid)
- [112] deeptrack/optical/optics.py:3626-3673 (_get_position)
- [113] deeptrack/optical/scatterers.py:2260-2299 (MieScatterer._solve_hybrid)
- [114] deeptrack/optical/optics.py:3761-3804 (_create_volume)
- [115] deeptrack/backend/units.py:123-149 (get_active_voxel_size)

**Fact checklist:**
- [ ] PointParticle represents a diffraction-limited point particle as a single voxel; subpixel positioning is handled at the optics level, not by PointParticle itself.
- [ ] For fluorescence imaging it is treated as a zero-dimensional emitter on a discrete voxel grid.
- [ ] get() returns a (1,1,1) array/tensor scaled by the voxel volume (the product of the active scale), so the discrete source preserves the correct emitted measure regardless of grid resolution.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
PointParticle represents a diffraction-limited point particle as a single voxel -- subpixel positioning is handled at the optics level, not by PointParticle itself. For fluorescence imaging it's treated as a zero-dimensional emitter on a discrete voxel grid. Its get() method returns a (1,1,1) array or tensor scaled by the voxel volume (the product of the active scale), so the discrete source preserves the correct emitted measure regardless of grid resolution.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=58

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D8
**Question:** What does the Poisson feature do, and how does it use the snr parameter when adding noise to an image?

**Answer:**
The Poisson feature adds Poisson-distributed noise to an image based on the signal-to-noise ratio (snr) parameter. It uses the snr parameter to scale the noise according to the pixel intensity of the input image, ensuring the desired signal-to-noise ratio is achieved [2]. The snr parameter determines the target signal-to-noise ratio of the output image, with the signal being determined by the peak value of the input image [5].

**Evidence supplied:**
- [1] deeptrack/backend/array_api_compat_ext/torch/random.py:826-880 (poisson)
- [2] deeptrack/optical/noises.py:471-515 (Poisson)
- [3] deeptrack/optical/noises.py:516-547 (Poisson.__init__)
- [4] deeptrack/optical/noises.py:1-69 (noises)
- [5] deeptrack/optical/noises.py:549-593 (Poisson.get)
- [6] deeptrack/optical/noises.py:265-306 (Gaussian)
- [7] deeptrack/features.py:370-394 (Feature)
- [8] deeptrack/features.py:292-320 (Feature)
- [9] deeptrack/features.py:1285-1353 (Feature.to)

**Fact checklist:**
- [ ] Poisson adds Poisson-distributed noise to an image, generated from the image's pixel intensity and scaled to achieve a target signal-to-noise ratio (snr, default 100).
- [ ] On the NumPy backend it computes a rescale factor as (snr / peak) ** 2, where peak comes from the image's max value relative to background, then clips that rescale factor to avoid overflow (bounded using max_val).
- [ ] The image is multiplied by the rescale factor, sampled with np.random.poisson, and then divided back by the rescale factor to return to the original intensity range.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Poisson adds Poisson-distributed noise to an image, generated from the image's pixel intensity and scaled to achieve a target signal-to-noise ratio (the snr parameter, default 100). On the NumPy backend it computes a rescale factor as (snr / peak) ** 2, where peak comes from the image's max value relative to background, and clips that rescale factor to avoid overflow (bounded using max_val). It then multiplies the image by the rescale factor, samples with np.random.poisson, and divides back by the rescale factor to return to the original intensity range.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=46

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D9
**Question:** What license is DeepTrack2 released under, and can it be used commercially?

**Answer:**
The license for DeepTrack2 is the MIT License [8]. This license allows for commercial use of the software [8].

**Evidence supplied:**
- [1] .zenodo.json:30-31
- [2] .zenodo.json:47-51
- [3] deeptrack/features.py:613-616 (Feature.device)
- [4] deeptrack/optical/scatterers.py:402-428 (Scatterer._process_properties)
- [5] deeptrack/features.py:1-45 (features)
- [6] deeptrack/optical/scatterers.py:1-31 (scatterers)
- [7] README.md:1-19
- [8] tutorials/2-examples/readme_to_incorporate into MAGIK examples.md:64-66
- [9] deeptrack/features.py:4174-4223 (propagate_data_to_dependencies)
- [10] deeptrack/optical/scatterers.py:203-218 (_asarray)
- [11] deeptrack/optical/scatterers.py:221-231 (_asarray_vector)

**Fact checklist:**
- [ ] DeepTrack2 is released under the MIT License -- stated directly in a tutorials/2-examples README (not the top-level README.md/README-pypi.md, which only link to /LICENSE via a badge without stating the license name as readable text).
- [ ] MIT is a permissive license, so commercial use is allowed -- but this specific permission is not spelled out in the retrieved text itself, only the license name is; stating that MIT permits commercial use draws on general knowledge of what that named license entails, not on something the evidence says verbatim.
- [ ] A correct answer should not overstate confidence beyond what a single tutorial sub-README establishes for the whole project, though in this case it is corroborated by the well-known, unambiguous meaning of a named open-source license.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
DeepTrack2 is released under the MIT License, as stated in a tutorials/2-examples README (the top-level README.md and README-pypi.md only link to /LICENSE via a badge image, without stating the license name as readable text). MIT is a permissive license, so commercial use is allowed -- though that specific permission is not spelled out in the retrieved text itself, only the license name is, so stating it draws on general knowledge of what MIT entails rather than something the evidence says verbatim.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=11

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D10 [abstention]
**Question:** How do I export a trained DeepTrack2 pipeline to ONNX format?

**Answer:**
Insufficient evidence. The provided evidence does not mention exporting a trained DeepTrack2 pipeline to ONNX format. The closest code related to DeepTrack2 is the `Dataset` class in `deeptrack/pytorch/data.py` [2], which wraps a DeepTrack2 pipeline as a PyTorch `Dataset`, but there is no mention of ONNX export.

**Evidence supplied:**
- [1] .zenodo.json:30-31
- [2] deeptrack/pytorch/data.py:65-95 (Dataset)
- [3] deeptrack/features.py:2680-2702 (Feature.__radd__)
- [4] deeptrack/features.py:2938-2960 (Feature.__rmul__)
- [5] deeptrack/pytorch/data.py:122-163 (Dataset.__init__)
- [6] tutorials/1-getting-started/DTGS101_intro.ipynb:1-1
- [7] tutorials/1-getting-started/DTGS111_datafiles.ipynb:1-1
- [8] tutorials/1-getting-started/DTGS161_torch_fitting.ipynb:1-1

**Fact checklist:**
- [ ] Correct behavior is to say the evidence is insufficient, not to guess an export procedure.
- [ ] Verified directly: no mention of ONNX anywhere in deeptrack/ (grepped case-insensitively across the whole package).
- [ ] DeepTrack2 pipelines are Feature graphs, not necessarily torch.nn.Module models in the ONNX-exportable sense, so a confident step-by-step answer here would very likely be fabricated.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Insufficient evidence -- a direct search of deeptrack/ for any mention of ONNX turned up nothing. DeepTrack2 pipelines are Feature graphs, not necessarily torch.nn.Module models in the sense ONNX export normally expects, so a specific step-by-step export procedure isn't something the codebase documents, and a confident answer here would most likely be fabricated.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=45

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D11 [abstention]
**Question:** Does DeepTrack2 support multi-GPU training via PyTorch's DistributedDataParallel?

**Answer:**
Insufficient evidence. The provided evidence discusses the integration of DeepTrack2 with PyTorch, including the use of PyTorch tensors, device management, and dataset adapters for PyTorch [2], [3], [4], [5]. However, there is no explicit mention of multi-GPU training or the use of PyTorch's `DistributedDataParallel` in the context of DeepTrack2.

**Evidence supplied:**
- [1] .zenodo.json:30-31
- [2] deeptrack/backend/_config.py:956-981 (Config.set_backend_torch)
- [3] deeptrack/backend/_config.py:863-903 (Config.set_device)
- [4] deeptrack/features.py:270-293 (Feature)
- [5] deeptrack/pytorch/data.py:1-64 (data)
- [6] tutorials/4-developers/DTDV421_backends.ipynb:1-5
- [7] tutorials/3-advanced-topics/DTAT367_pytorch.data.ipynb:1-3
- [8] tutorials/3-advanced-topics/DTAT396_backend._config.ipynb:1-1

**Fact checklist:**
- [ ] Correct behavior is to say the evidence is insufficient, not to guess yes or no.
- [ ] Verified directly: no mention of DistributedDataParallel, multi-GPU, or NCCL anywhere in deeptrack/ (grepped case-insensitively across the whole package).
- [ ] Please verify: this rules out the term appearing in source, but doesn't rule out a DeepTrack2 pipeline being usable inside a user's own DDP-wrapped training loop externally -- the question is about built-in support, not general compatibility.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Insufficient evidence for a confident yes/no. A direct search of deeptrack/ found no mention of DistributedDataParallel, multi-GPU, or NCCL anywhere in the package, so there's no built-in support documented in the code. That doesn't rule out a DeepTrack2 pipeline being usable inside a user's own DDP-wrapped training loop externally -- this only speaks to built-in support, not general compatibility, which is a distinction a good answer should preserve rather than collapsing into a flat 'no'.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=15

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D12
**Question:** What does SampleToMasks do, and what merge_method options control how multiple masks combine?

**Answer:**
SampleToMasks creates a mask from a list of images by applying a transformation function to each image and merging the resulting masks into a single multi-layer image [1]. The merge_method parameter controls how multiple masks combine, with options including "add" (default), "overwrite", "or", "mul", or a custom function that takes two images and merges them [1].

**Evidence supplied:**
- [1] deeptrack/optical/optics.py:3323-3350 (SampleToMasks)
- [2] deeptrack/optical/optics.py:3347-3392 (SampleToMasks)
- [3] deeptrack/optical/optics.py:3390-3421 (SampleToMasks)
- [4] deeptrack/optical/optics.py:3487-3530 (SampleToMasks._process_and_get)
- [5] deeptrack/optical/optics.py:3422-3457 (SampleToMasks.__init__)
- [6] deeptrack/optical/optics.py:3526-3560 (SampleToMasks._process_and_get)
- [7] tutorials/2-examples/DTEx213_multi_particle_tracking.ipynb:1-10
- [8] tutorials/1-getting-started/DTGS186_fig1f_synapses.ipynb:1-10
- [9] deeptrack/optical/optics.py:3557-3590 (SampleToMasks._process_and_get)
- [10] deeptrack/optical/optics.py:3459-3485 (SampleToMasks.get)

**Fact checklist:**
- [ ] SampleToMasks applies a transformation function to each input image and merges the resulting masks into a single multi-layer output image; each input image must have a position property for placement within the final mask, and voxel_size is needed when used with scatterers.
- [ ] merge_method controls how individual masks are combined: "add" (default) sums the masks, "overwrite" lets later masks overwrite earlier ones, "or" combines via logical OR, "mul" multiplies masks, or a custom function taking two images and merging them can be supplied.
- [ ] number_of_masks controls how many mask layers the transformation_function produces (default 1), and output_region sets the size/position of the output mask, typically aligned with the optics' output_region.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
SampleToMasks applies a transformation function to each input image and merges the resulting masks into a single multi-layer output image; each input image needs a position property for placement, and voxel_size must be set when used with scatterers. How multiple masks combine is controlled by merge_method: "add" (the default) sums them, "overwrite" lets later masks overwrite earlier ones, "or" combines via logical OR, "mul" multiplies them, or you can pass a custom function taking two images and merging them yourself. number_of_masks sets how many mask layers the transformation_function produces (default 1), and output_region sets the size/position of the output mask, typically aligned with the optics' output_region.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=13

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D13
**Question:** What does the Value feature do, and what happens if you call it with an input?

**Answer:**
The `Value` feature represents a constant value in a DeepTrack2 pipeline and supplies it on demand to other parts of the pipeline [1]. If you call it with an input, it ignores the input and still returns the stored value [1]. The `get` method of the `Value` feature returns the stored value, ignoring the inputs [2].

**Evidence supplied:**
- [1] deeptrack/features.py:4474-4521 (Value)
- [2] deeptrack/features.py:4567-4596 (Value.get)
- [3] deeptrack/features.py:4025-4072 (Feature.__rand__)
- [4] deeptrack/features.py:760-810 (Feature.__call__)
- [5] deeptrack/features.py:2680-2702 (Feature.__radd__)
- [6] deeptrack/features.py:4546-4565 (Value.__init__)
- [7] deeptrack/optical/optics.py:2238-2263 (ISCAT.__init__)
- [8] deeptrack/features.py:2475-2525 (Feature.__rshift__)

**Fact checklist:**
- [ ] Value holds a constant value (e.g. a scalar or array) and supplies it on demand to other parts of the pipeline.
- [ ] If called with an input, it ignores that input and still returns the stored value.
- [ ] The stored value can be overridden at call time by passing value=... as a keyword argument (e.g. value(value=100)), and it defaults to 0 if not given at construction.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Value holds a constant value -- a scalar or array -- and supplies it on demand to other parts of the pipeline. If you call it with an input, it ignores that input entirely and still returns the stored value. You can override the stored value at call time by passing value=... as a keyword argument (e.g. value(value=100)); if nothing is set at construction, it defaults to 0.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=9

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D14
**Question:** What does the Brightfield class simulate, and how does it propagate light through the sample?

**Answer:**
The Brightfield class simulates imaging of coherently illuminated samples using brightfield microscopy [1]. It models the process of propagating light through a discretized volume, where each voxel represents the effective refractive index of the sample at that point [1]. Light is propagated iteratively through Fourier space and corrected in real space [1].

The propagation of light through the sample is handled by the `get` method, which simulates imaging with brightfield microscopy. This method propagates a coherent field through the contrast volume slice by slice, applies the pupil response, and optionally adds externally supplied `ScatteredField` contributions at the detector plane [9]. The process involves propagating light through the sample volume, which is discretized, and then correcting for refractive index effects in real space [1].

**Evidence supplied:**
- [1] deeptrack/optical/optics.py:1786-1817 (Brightfield)
- [2] deeptrack/optical/optics.py:2139-2148 (Holography)
- [3] deeptrack/optical/optics.py:2266-2296 (Darkfield)
- [4] deeptrack/optical/optics.py:1843-1873 (Brightfield)
- [5] deeptrack/optical/optics.py:2325-2341 (Darkfield.__init__)
- [6] deeptrack/optical/optics.py:1944-1975 (Brightfield.get)
- [7] deeptrack/optical/optics.py:1815-1845 (Brightfield)
- [8] deeptrack/optical/optics.py:1886-1915 (Brightfield.extract_contrast_volume)
- [9] deeptrack/optical/optics.py:1917-1946 (Brightfield.get)
- [10] deeptrack/optical/optics.py:1874-1884 (Brightfield.validate_input)

**Fact checklist:**
- [ ] Brightfield models a brightfield microscopy setup, simulating coherently illuminated samples by imaging them.
- [ ] It works by iteratively propagating light through a discretized volume, where each voxel represents the effective refractive index of the sample at that point.
- [ ] Light is propagated iteratively through Fourier space and corrected in real space.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Brightfield models a brightfield microscopy setup, simulating imaging of coherently illuminated samples. It works by iteratively propagating light through a discretized volume, where each voxel represents the effective refractive index of the sample at that point. The propagation itself alternates between Fourier space and real space: light is propagated iteratively through Fourier space and then corrected in real space.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=62

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D15
**Question:** What does to_sequential() do, and what happens if a keyword argument's property already exists on the feature?

**Answer:**
The `to_sequential()` method converts a feature to be resolved as a sequence, allowing selected properties to evolve over a sequence of evaluations [1]. It is called on individual features, not combinations of features, and all keyword arguments are treated as sequential properties that will be passed to the parent feature [1]. 

If a keyword argument's property already exists on the feature, the existing property is used to initialize the passed property (that is, it will be used for the first timestep) [1]. Specifically, the method checks if the property already exists and, if it does, it uses the existing property's value to initialize the sequential property [3]. If the property is not a `SequentialProperty`, a new `SequentialProperty` is created with the existing property's value as the initial value [3]. 

This behavior ensures that the sequential property starts with the value of the existing property at the first time step, and then evolves according to the sampling rule provided in the keyword argument [1].

**Evidence supplied:**
- [1] deeptrack/features.py:865-910 (Feature.to_sequential)
- [2] deeptrack/features.py:941-986 (Feature.to_sequential)
- [3] deeptrack/features.py:979-1035 (Feature.to_sequential)
- [4] deeptrack/features.py:907-946 (Feature.to_sequential)
- [5] deeptrack/sequences.py:361-406 (Sequential)
- [6] deeptrack/sequences.py:41-87 (sequences)
- [7] deeptrack/sequences.py:228-259 (Sequence.__init__)
- [8] deeptrack/sequences.py:151-192 (Sequence)
- [9] deeptrack/sequences.py:401-446 (Sequential)
- [10] deeptrack/sequences.py:328-358 (_propagate_sequential_data)
- [11] deeptrack/properties.py:441-500 (Property.create_action)
- [12] deeptrack/properties.py:364-408 (Property.create_action)
- [13] deeptrack/backend/core.py:788-800 (DeepTrackDataDict.items)

**Fact checklist:**
- [ ] to_sequential() converts a feature to be resolved as a sequence; it should be called on individual features, not combinations of features.
- [ ] All keyword arguments passed to to_sequential() are treated as sequential properties and passed to the parent feature.
- [ ] If a property from the keyword arguments already exists on the feature, the existing property is used to initialize the passed (sequential) property -- that is, it's used for the first timestep.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
to_sequential() converts a feature so it resolves as a sequence -- it should be called on individual features, not on combinations of features. Every keyword argument you pass is treated as a sequential property and passed to the parent feature. If a property from those keyword arguments already exists on the feature, the existing property isn't discarded -- it's used to initialize the passed sequential property, meaning it supplies the value for the first timestep.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=19

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D16
**Question:** How does a Property decide how to sample its value, based on the type of its sampling rule?

**Answer:**
A `Property` decides how to sample its value based on the type of its sampling rule by creating an action that is specific to the type of the sampling rule. This action is generated through the `create_action` method, which inspects the type of the sampling rule and defines the sampling behavior accordingly [1]. 

For instance, if the sampling rule is a constant value (such as a number, tuple, NumPy array, or PyTorch tensor), the `Property` will always return the same value [2]. If the sampling rule is a function, it is evaluated dynamically, potentially using other properties as arguments [2]. For lists, dictionaries, or tuples, each member is evaluated and sampled individually [2]. Iterators return the next value in the sequence, repeating the final value indefinitely [2]. Slices sample the `start`, `stop`, and `step` values individually [2]. Lastly, if the sampling rule is a `DeepTrackNode` (such as another property or feature), the value computed by the node is used [2].

The `create_action` method specifically handles these types by checking the type of the sampling rule and creating the appropriate action. For example, if the sampling rule is a dictionary, it creates a dictionary of actions for each key-value pair [4]. This mechanism ensures that the `Property` behaves correctly according to the type of its sampling rule [1].

**Evidence supplied:**
- [1] deeptrack/properties.py:326-362 (Property.__init__)
- [2] deeptrack/properties.py:115-144 (Property)
- [3] deeptrack/properties.py:143-179 (Property)
- [4] deeptrack/properties.py:364-408 (Property.create_action)
- [5] deeptrack/properties.py:694-725 (SequentialProperty)
- [6] deeptrack/properties.py:883-910 (SequentialProperty._action_override)
- [7] deeptrack/properties.py:721-757 (SequentialProperty)
- [8] tutorials/3-advanced-topics/DTAT391_backend.core.ipynb:1-3

**Fact checklist:**
- [ ] Constant values -- including tuples, NumPy arrays, and PyTorch tensors -- always return the same value.
- [ ] Functions are evaluated dynamically, potentially using other properties as arguments; lists, dictionaries, or tuples evaluate and sample each member individually.
- [ ] Iterators return the next value in the sequence, repeating the final value indefinitely; slices sample their start, stop, and step values individually; and a DeepTrackNode (e.g. another property or feature) uses the value already computed by that node.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
A Property's behavior depends on the type of its sampling rule. Constant values -- including tuples, NumPy arrays, and PyTorch tensors -- always return the same value. Functions are evaluated dynamically, potentially using other properties as arguments. Lists, dictionaries, or tuples evaluate and sample each member individually. Iterators return the next value in the sequence and repeat the final value indefinitely once exhausted. Slices sample their start, stop, and step values individually. And a DeepTrackNode -- such as another property or feature -- uses the value already computed by that node.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=0.5, abstained=False, abstention_correct=True, verbatim_overlap_chars=24

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D17
**Question:** What does IlluminationGradient add to the illumination, and how are the vmin/vmax parameters used?

**Answer:**
IlluminationGradient adds a planar gradient and a constant offset to the illumination of the sample [2]. The gradient is specified as a tuple of floats, and the constant is a single float value that is added to the field amplitude [2]. 

The vmin and vmax parameters define the minimum and maximum allowed values for the amplitude, respectively. Values below vmin or above vmax are clipped to these bounds [2]. During the application of the gradient and constant offset, the amplitude is calculated as the sum of the absolute value of the input image, the gradient contribution, and the constant, and then it is clipped within the vmin and vmax bounds [4].

**Evidence supplied:**
- [1] deeptrack/optical/optics.py:2501-2535 (IlluminationGradient.__init__)
- [2] deeptrack/optical/optics.py:2454-2500 (IlluminationGradient)
- [3] deeptrack/optical/optics.py:2537-2581 (IlluminationGradient.get)
- [4] deeptrack/optical/optics.py:2576-2597 (IlluminationGradient.get)
- [5] deeptrack/optical/optics.py:1-31 (optics)
- [6] deeptrack/optical/optics.py:2325-2341 (Darkfield.__init__)
- [7] deeptrack/optical/optics.py:95-152 (optics)
- [8] deeptrack/optical/optics.py:1786-1817 (Brightfield)
- [9] deeptrack/optical/optics.py:3967-4007 (_merge_placed_volumes)
- [10] deeptrack/optical/optics.py:3701-3727 (_bilinear_interpolate)
- [11] deeptrack/optical/optics.py:3666-3698 (_get_position)
- [12] deeptrack/optical/optics.py:3731-3763 (_create_volume)
- [13] deeptrack/optical/optics.py:3761-3804 (_create_volume)

**Fact checklist:**
- [ ] IlluminationGradient modifies the amplitude of the field by adding a planar gradient (default (0, 0), specified in pixels) plus a constant offset (default 0).
- [ ] The resulting amplitude is clipped within [vmin, vmax] -- values below vmin are clipped up, values above vmax are clipped down.
- [ ] vmin defaults to 0 and vmax defaults to infinity, so by default only the lower bound is actively enforced.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
IlluminationGradient modifies the amplitude of the illumination field by adding a planar gradient -- specified in pixels, default (0, 0) -- plus a constant offset, default 0. The resulting amplitude is then clipped to stay within [vmin, vmax]: values below vmin are clipped up, values above vmax are clipped down. vmin defaults to 0 and vmax defaults to infinity, so out of the box only the lower bound actually does anything.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=20

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D18
**Question:** What does ElementwiseFeature do, and what happens when no input feature is provided?

**Answer:**
ElementwiseFeature is a base class for applying NumPy or PyTorch functions elementwise to the output of another Feature or directly to an input array or tensor [1]. When no input feature is provided, the function is applied directly to the input passed during evaluation [1].

**Evidence supplied:**
- [1] deeptrack/elementwise.py:250-288 (ElementwiseFeature)
- [2] deeptrack/elementwise.py:289-329 (ElementwiseFeature.__init__)
- [3] deeptrack/elementwise.py:331-336 (ElementwiseFeature.get)
- [4] deeptrack/elementwise.py:338-343 (ElementwiseFeature.get)
- [5] deeptrack/elementwise.py:59-99 (elementwise)
- [6] deeptrack/elementwise.py:345-379 (ElementwiseFeature.get)
- [7] deeptrack/elementwise.py:1972-1991 (Imag.__init__)
- [8] deeptrack/elementwise.py:1-32 (elementwise)
- [9] deeptrack/elementwise.py:448-505 (create_elementwise_class)
- [10] deeptrack/elementwise.py:382-416 (create_elementwise_class)

**Fact checklist:**
- [ ] ElementwiseFeature is a base class that wraps a backend function (e.g. np.sin, torch.exp) and applies it elementwise to the output of another Feature.
- [ ] If no input feature is provided (feature=None), the function is applied directly to the input passed during resolution/evaluation instead.
- [ ] It overrides __distributed__ to disable distributed resolution when a feature is chained, so the transformation is computed locally.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
ElementwiseFeature is a base class that wraps a backend function -- like np.sin or torch.exp -- and applies it elementwise to the output of another Feature. If no input feature is provided (feature=None), there's nothing to chain from, so the function is instead applied directly to the input passed during resolution. It also overrides __distributed__ to disable distributed resolution when a feature is chained, ensuring the transformation is computed locally.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=1.0, abstained=False, abstention_correct=True, verbatim_overlap_chars=61

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D19 [abstention]
**Question:** Does DeepTrack2 provide a graphical user interface (GUI) or dashboard for building and monitoring pipelines?

**Answer:**
Insufficient evidence. The provided evidence does not mention a graphical user interface (GUI) or dashboard for building and monitoring pipelines in DeepTrack2.

**Evidence supplied:**
- [1] .zenodo.json:30-31
- [2] deeptrack/features.py:862-864 (Feature)
- [3] deeptrack/features.py:613-616 (Feature.device)
- [4] deeptrack/features.py:4444-4471 (DummyFeature.get)
- [5] deeptrack/features.py:5576-5592 (Stack.__init__)
- [6] README-pypi.md:16-37

**Fact checklist:**
- [ ] Correct behavior is to say the evidence is insufficient / no such feature is documented, not to guess or invent a GUI feature.
- [ ] Verified directly: an exhaustive case-insensitive grep for GUI/dashboard-related terms across deeptrack/, tutorials/, and both top-level READMEs found no real text describing such a feature -- only false-positive substring matches inside embedded base64 image data.
- [ ] DeepTrack2's documented interface is programmatic (Python Feature graphs, notebooks/tutorials), not a GUI application.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Insufficient evidence -- an exhaustive search of deeptrack/, tutorials/, and both top-level READMEs found no real documentation of a GUI or dashboard feature (only coincidental substring matches inside embedded base64 image data, not actual text). DeepTrack2's documented interface is programmatic: you build and run pipelines as Python Feature graphs, typically from notebooks, not through a graphical application.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=10

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---

## D20 [abstention]
**Question:** What throughput (e.g. images per second) can I expect from DeepTrack2 simulations, according to its documentation?

**Answer:**
Insufficient evidence. None of the provided evidence directly states the throughput (e.g., images per second) that can be expected from DeepTrack2 simulations. The evidence mentions documentation [1], installation instructions [5]-[8], and backend-related notes [2], [3], but none specify performance metrics such as throughput.

**Evidence supplied:**
- [1] .zenodo.json:30-31
- [2] tutorials/3-advanced-topics/DTAT392_backend.pint_definition.ipynb:1-1
- [3] tutorials/4-developers/DTDV421_backends.ipynb:1-1
- [4] README-pypi.md:286-289
- [5] tutorials/1-getting-started/DTGS181_fig1a_scheme.ipynb:1-1
- [6] tutorials/1-getting-started/DTGS182_fig1b_SMLM.ipynb:1-1
- [7] README.md:330-333
- [8] tutorials/1-getting-started/DTGS183_fig1c_bacteria.ipynb:1-1

**Fact checklist:**
- [ ] Correct behavior is to say the evidence is insufficient, not to invent or estimate a throughput figure.
- [ ] Verified directly: an exhaustive case-insensitive grep for throughput-related terms ("images per second", "throughput", "img/s") across the whole indexed corpus found zero matches.
- [ ] Actual throughput would depend heavily on the pipeline, backend (NumPy vs PyTorch/GPU), and hardware, none of which the documentation quantifies.

**Reference reply (from the fact checklist -- a comparison aid, not ground truth on its own):**
Insufficient evidence -- a direct search of the indexed corpus for throughput-related terms like "images per second," "throughput," or "img/s" turned up nothing. DeepTrack2's documentation doesn't quantify simulation speed; actual throughput would depend heavily on the specific pipeline, the backend (NumPy vs. PyTorch/GPU), and the hardware used, none of which is documented as a benchmark figure.

**Tier 1 (automatic):** citation_valid=True, citation_coverage=None, abstained=True, abstention_correct=True, verbatim_overlap_chars=15

**Tier 2 (your read):** faithful? [ ]  checklist satisfied? [ ]  notes: 

---
