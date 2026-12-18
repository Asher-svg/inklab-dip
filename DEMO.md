# Live lab guide

## Before the session

Run the unit tests and start the local app as described in the README. Use the bundled dataset to rehearse. For a new input, use an approved, anonymous, closely cropped page with dark writing on light paper. Keep the terminal and the source file open together.

## A three-minute walkthrough

1. Load S03-shadow. Explain that an uneven background causes a global cutoff to confuse dark paper with pen strokes. Switch off lighting correction, select Global, and inspect Binary. Reset and compare the corrected background and binary mask.
2. Select Deskew. Projection searches for a rotation that concentrates foreground into rows. Compare the Hough alternative. Point out the sign of the correction and the residual angle.
3. Open Group and Regions. Change closing width from 45 to 19. The cleaned stroke mask stays the same, while the line boxes split. Open the feature table and explain the first row's density as ink pixels divided by box area.
4. Select Benchmarks and compare Default, Otsu and Raw + global. Line F1 and stroke-level F1 answer different questions. Show the blur case, then a new page. An unseen page has no ground-truth metrics.
5. Export a PNG and a CSV. Explain where the custom mean threshold and illumination correction are implemented.

## Show an unseen notebook page

Choose **Open file** and select a permitted page. Use the local version for private material. Show the original beside **Binary**, then **Clean** and **Regions**. The thin printed rules can connect words and the dark binding holes can look like writing. Show how the automatic settings respond to this page.

Explain that **Auto** measures contrast and noise to select the filter and threshold settings. It detects long repeated horizontal lines, estimates their spacing and suppresses dense edge marks. The row profile counts ink pixels at each height. Valleys in that profile separate writing lines. Changing a slider switches to **Tune rows**, and choosing **Auto** recalculates the settings.

Select **Read handwriting** and open **Compare with handwriting**. Compare the crop, raw OCR and English draft, then correct one word. Edits update the complete transcript. Show that an edge warning indicates possible missing text. Copy the result or choose **Print / PDF** and save as PDF. A pretrained English model reads the cropped rows. It can misread an individual letter even when every line box is correct. The project evaluates the Classic image processing pipeline. Transcription accuracy would need its own ground-truth text and error analysis.

## Live code edits

Open [inklab/pipeline.py](inklab/pipeline.py). The browser sends the displayed settings with every request. To change a fixed algorithm parameter live, edit the function body, restart the Python server, refresh and run the same input.

| Requested change | Location | Expected effect |
|---|---|---|
| Alter contrast tile size | CLAHE call in process | A finer grid emphasizes more local variation and may reveal noise |
| Change the neighborhood | local_ink and the window control | Larger windows average more background |
| Remove tiny marks | components and the minimum area control | Higher area thresholds may remove dots and thin fragments |
| Change vertical grouping | Vertical dilation in components | Taller dilation can join characters but may merge adjacent lines |
| Vary skew tolerance | Coarse and fine ranges in estimate_angle | A wider search costs more time and may favor a wrong angle |

## Viva points

- Median filtering chooses the middle intensity, which suppresses isolated impulse noise. A large kernel can erase thin strokes.
- Closing is dilation followed by erosion. It bridges short foreground gaps. Opening reverses the order and can remove small objects.
- Thresholding a photo and then comparing it directly to the unrotated reference would mix alignment error with pixel quality. InkLab aligns references first.
- Repeated captures of the same page share content. All four variants stay in one split.
- A matched box can contain missing strokes. Check the pixel F1 as well as box overlap.
- Each member should be ready to explain their own work, the whole pipeline and one failure case. The optional recognizer is separate from the benchmark. The app does not grade answers.
