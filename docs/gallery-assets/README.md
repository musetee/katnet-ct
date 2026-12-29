# Matched CT display images

The [KatNet reconstruction gallery](https://katnet.musetee.org/gallery) shows the same axial slice from one full-dose Mayo chest CT scan. These files contain masked display pixels. The viewer downloads the other window or a signed map when selected.

| Prefix | Display |
| --- | --- |
| soft | Soft tissue, width 400 HU and level 40 HU |
| lung | Lung, width 1500 HU and level −600 HU |
| d4 | CTorch minus diffct, saturation at ±4 HU |
| d100 | CTorch minus diffct, saturation at ±100 HU |

The signed maps were computed in HU before display clipping. Red indicates higher CTorch values and blue indicates lower values.

## Image credits and software

- Images adapted by reconstruction, subtraction, masking, windowing and cropping from McCollough C, Chen B, Holmes III D, Duan X, Yu Z, Yu L, Leng S, Fletcher J (2020). *Low Dose CT Image and Projection Data (LDCT-and-Projection-data)*, version 8. The Cancer Imaging Archive. [Dataset DOI](https://doi.org/10.7937/9NPB-2637). [Chest data license, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The National Institute of Biomedical Imaging and Bioengineering supported data collection under EB017095 and EB017185, Cynthia McCollough, PI.
- Jiang X, Gang GJ, Stayman JW (2025). [CTorch](https://arxiv.org/abs/2503.16741). CTorch 2.0.0 © The Johns Hopkins University. No toolkit code or binary is included.
- Sun Y. [diffct software](https://doi.org/10.5281/zenodo.14999333), version 2.5.4. Sun Y, Schneider LS, Ye C, Maier A (2026). [Differentiable CT operators from circular orbits to arbitrary trajectories](https://doi.org/10.20944/preprints202605.1446.v2).
- Yang Z, Liu H, Xu Q, Zöllner FG. [KatNet](https://doi.org/10.5281/zenodo.25642919), a differentiable Katsevich reconstruction framework for real helical CT projection data.
