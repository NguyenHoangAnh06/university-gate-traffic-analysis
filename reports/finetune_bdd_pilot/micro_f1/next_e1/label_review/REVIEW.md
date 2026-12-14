# R-LiViT label review

Six seeded examples were selected across two cameras, with one example per camera for each of the three sampling groups. Green denotes a reference box, orange a prediction and magenta the sampled box. Adjacent panels are four source indices apart. These examples support qualitative inspection of the annotation rules and detector errors.

| Camera | Frame | Sampling group | Visual observation |
|---|---|---|---|
| 3 | 095_18 | Random reference | The sampled reference is near a bright signal and a dark curb. The adjacent frame shows a narrow visible person. The current crop is ambiguous under glare. |
| 3 | 098_18 | Near confidence threshold | The sampled person prediction spans the front windshield and roof edge of a moving car. The adjacent view makes the vehicle clear. Likely detector false positive. |
| 3 | 091_42 | Unmatched prediction | Apparent person behind a tram window. Inclusion depends on the dataset's treatment of passengers inside vehicles. Unverified reference omission. |
| 7 | 170_38 | Random reference | Two narrow figures near the dark building edge are visible across both frames. The nearby boxes show how little texture is available after occlusion and low light. |
| 7 | 196_06 | Near confidence threshold | Several closely spaced people near the railing have overlapping predictions. Box extent and assignment are ambiguous. |
| 7 | 196_46 | Unmatched prediction | Several figures overlap near the railing. Adjacent view still leaves uncertainty over whether the unmatched box duplicates a labeled person or covers another figure. |

[Image pairs](dev_label_review.jpg) · [Sampling manifest](sample.json)
