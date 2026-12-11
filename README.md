# License Plate Recognition System

Reads South African licence plates from vehicle images. Given an image, the system finds the plate, reads the characters, checks them against South African plate formats and returns the registration number with a confidence score and a timestamp as JSON. If it is not confident enough in a reading, it rejects it rather than guessing.

**Test result:** 12 of 15 test images passed, with no wrong plates returned (see [Test results](#test-results)).

## Contents
- [Running the system](#running-the-system)
- [Technical approach](#technical-approach)
- [Test results](#test-results)
- [Production considerations](#production-considerations)
- [Engineering questions](#engineering-questions)

## Running the system

### Required software
- Python 3 (developed and tested on Python 3.14.2, Windows 11)
- No GPU needed; everything runs on CPU
- Internet access for the first install only (packages and the ~5 MB OCR model download)

### Dependencies
All dependencies are in `requirements.txt`:

| Package | Used for |
|---|---|
| ultralytics | YOLOv8 licence plate detection |
| fast-plate-ocr | Plate-specific OCR (reading the characters) |
| opencv-python | Image loading, cropping and contrast enhancement |
| torch, torchvision | Required by ultralytics |
| numpy, onnxruntime | Required by OpenCV and fast-plate-ocr |

The versions are pinned. While testing, a borderline plate gave different results on two
machines with different library versions, so the exact versions used for the test results
are recorded.

The plate detection model is included in `models/LP-detection.pt`.

### Installation
On Windows, run `setup.bat`, or do the same steps manually:

```
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

The OCR model downloads automatically the first time the system runs.

### Usage
Run from the project folder.

**One image** - prints the result as JSON:
```
python source_code/alpr.py sample_images/07_night_rain.jpg
```
```json
{
  "plate": "FX85THGP",
  "confidence": 0.99,
  "timestamp": "2026-12-11T10:12:47+02:00",
  "status": "success",
  "raw_read": "FX85THGP",
  "format": "exact",
  "ocr_confidence": 0.99,
  "detector_confidence": 0.83
}
```

`status` is one of `success`, `low_confidence` (a plate was read but not trusted, so
`plate` is `null`), `no_plate_detected` or `error` (unreadable image).

**A folder of images** - prints a result for each image, then a summary table. If the folder
contains an `expected.csv` (columns `image,expected`), each result is marked Pass or Fail:
```
python source_code/alpr.py sample_images
```
The output of this run is saved in `example_results/results.txt`.

## Technical approach

### Architecture
![Architecture diagram](architecture_diagram/architecture.png)

The flow of the system is as follows:

`image input → plate detection → plate extraction → OCR → validation → confidence → timestamp → JSON output`

- By keeping each stage separate, failures can be distinguished as `error`, `no_plate_detected` or `low_confidence`.
- Stages can be swapped out during development without changes to the others; the OCR was swapped this way.
- Each image is checked for up to 5 possible plates. Each plate is read twice, every reading is scored, and the best reading is kept. It is only returned if it passes the 0.75 threshold.

### Plate detection
Plates are found with a YOLOv8 model trained for licence plates (`models/LP-detection.pt`, via `ultralytics`).

- Boxes with a detector confidence of 0.15 or more are kept, up to the best 5. The cut-off was chosen to be low because the model was not trained on SA plates, and it detected SA plates at only 0.22–0.53 confidence.
- The detector's confidence is not used in the final score, since it only measures whether the box is a plate, not whether the text is correct.

### Plate extraction
Each box is cropped with 5% padding on the sides and 15% above and below, so edge characters are not cut off. Each crop is read in two versions: the original, and a contrast-boosted version (CLAHE) for dark or shadowed plates.

### OCR
The characters are read with **fast-plate-ocr**. This model was built for licence plates, is trained on plates from 65+ countries, and returns a probability for each character.

**OCR confidence = the probability of the least certain character**

One incorrect character makes the entire plate incorrect, so the reading can only be as reliable as its weakest character.

### Validation
The OCR text is checked against South African plate formats:

| Format | Layout | Example |
|---|---|---|
| Gauteng (old) | LLL DDD GP | ABC123GP |
| Gauteng | LL DD LL GP | AB12CDGP |
| KwaZulu-Natal | LL DD LL ZN | BL00MYZN |
| Eastern Cape | LLL DDD EC | BCD123EC |
| Personalised | up to 7 characters + province | 107RAMGP |

(L = letter, D = digit)

Three known OCR errors are corrected:
1. **Letter/digit mix-ups, fixed by position:** each position in a format must be a letter or a digit, so a digit position reading `S` becomes `5` and a letter position reading `0` becomes `O` (also I/1, B/8, Z/2, G/6).
2. **The provincial emblem read as an extra character:** one extra character before the province code is dropped (`KV69KYPGP` becomes `KV69KYGP`).
3. **A cut-off province code:** the OCR model was not trained on SA plates and often drops the last letter (`FX85THG` becomes `FX85THGP`). This is only completed if the rest of the plate matches a format exactly and the letter can mean only one province (G = GP, Z = ZN, E = EC). If no province letter was read at all (`DS89FY`), the province is never guessed and the reading is rejected.

Each reading is labelled by how it passed validation: `exact` (matched as read), `corrected` (matched after one of the fixes above), `personalised` (only the province code and length could be checked) or `null` (not an SA plate format). This label sets the format factor used in the confidence calculation.

### Confidence calculation

**confidence = OCR confidence × format factor**

| Format result | Format factor |
|---|---|
| exact | 1.0 |
| corrected | 0.9 |
| personalised | 0.8 |
| not an SA plate format | 0.0 |

A plate is returned only if its confidence is 0.75 or higher. This level was chosen as the value between the highest scored wrong reading (0.69) and the lowest scoring correct reading (0.79). This value however would need further tuning on more than the 15 test images if it were to go into production.

### Key decisions
- Switched from EasyOCR to fast-plate-ocr. EasyOCR passed only 5 of 15 test images, and its confidence could not tell a correct plate from a wrong one: a wrong and a correct reading both scored 0.65. fast-plate-ocr passed 12 of 15.
- Detector confidence was left out of the final score, since including it lowered every result and it says nothing about whether the characters were read correctly.
- The least certain character sets the OCR confidence, since one wrong character makes the whole plate wrong.
- Corrected readings are trusted less, using the 0.9 format factor.
- The system never guesses: an uncertain plate is rejected rather than returned, since a wrong plate would do more harm than a missed plate.
- Library versions are pinned in `requirements.txt`, since one borderline image gave different results on two machines with different library versions.

### Known limitations
- Only Gauteng, KwaZulu-Natal, Eastern Cape and personalised plate formats are supported. Plates from other provinces (e.g. Western Cape `CA 123-456`) and foreign plates are rejected as `low_confidence`. Each new format is a one-line addition to `plate_formats`.
- Older KwaZulu-Natal plates (issued before December 2023) use a different format and are not supported.
- Only one plate per image is returned. image4 contains two plates and the second was not detected.
- Plates under about 20 pixels tall cannot be read reliably (image4's plate is about 17 pixels tall).
- Neither the detection model nor the OCR model was trained on South African plates. This causes the low detector confidences and the cut-off province codes, which validation works around rather than fixes.
- The 0.75 threshold is based on only 15 test images.
- The models are loaded every time the program runs, so a single image takes a few seconds. Folder mode loads them once for all images.

## Test results
The system was tested on 15 images (`sample_images/`, sources in `sample_images/SOURCES.md`). Expected plates are in `sample_images/expected.csv`, and the full output is in `example_results/results.txt`.

| Image | Condition | Expected | Detected | Confidence | Result |
|---|---|---|---|---|---|
| 07_night_rain.jpg | Night, rain | FX85THGP | FX85THGP | 0.99 | Pass |
| 08_harsh_sun.jpg | Harsh sunlight | FX85THGP | FX85THGP | 0.90 | Pass |
| 09_overcast.jpg | Overcast | FX85THGP | FX85THGP | 0.90 | Pass (province code completed) |
| 10_parking_garage.jpg | Parking garage | FX85THGP | FX85THGP | 0.97 | Pass |
| 11_parking_garage_2.jpg | Parking garage, second view | FX85THGP | FX85THGP | 0.90 | Pass (province code completed) |
| 12_shadowed.jpg | Plate in shadow | FX85THGP | FX85THGP | 0.93 | Pass |
| 13_no_plate_side_view.jpg | Vehicles, no plate visible | No plate | None | 0.00 | Pass |
| 14_no_car.jpg | No vehicle | No plate | None | 0.00 | Pass |
| 15_corrupt.jpg | Corrupt file | Error | Error | 0.00 | Pass |
| image1.jpeg | Personalised plate | 107RAMGP | 107RAMGP | 0.79 | Pass |
| image2.jpeg | Blurry, compressed | MX89GHGP | None | 0.69 | Fail (rejected) |
| image3.jpeg | Small plate | KV69KYGP | None | 0.57 | Fail (rejected) |
| image4.jpeg | Far away, two plates | DS89FYGP | None | 0.00 | Fail (rejected) |
| image5.jpeg | Low light | CB68PZZN | CB68PZZN | 0.86 | Pass |
| image6.jpeg | Small plate | BB39DKZN | BB39DKZN | 0.99 | Pass |

**Result: 12 of 15 passed, and no wrong plates were returned.** All three failures were the system refusing to answer, not answering wrongly.

**Failures:**
- **image2:** read as `MX80GHGP` (the 9 was read as 0). The format check could not catch this because MX80GHGP is a valid format, but the OCR was uncertain, so the confidence (0.69) was below the threshold and the plate was rejected. This is the closest case to a wrong plate being returned, and the reason the threshold is 0.75 rather than 0.70.
- **image3:** read correctly as `KV69KYG` and completed to KV69KYGP, but the OCR confidence was only 0.64 (0.57 after the 0.9 correction factor), so a correct reading was rejected.
- **image4:** the plate is only about 17 pixels tall. The OCR read `DS89FY` with no province letters, so the province was not guessed and the reading was rejected. The second plate in the image (KH08PYGP) was not detected.


## Production considerations
- **Dedicated ALPR cameras** with infrared lighting would improve night-time detection, and with enough resolution the plates would be 100+ pixels tall. Most of the test failures were caused by small or blurry plates.
- **Reading from video instead of photos** would improve accuracy, since the plate can be tracked across multiple frames instead of a single one, and the reading that most frames agree on can be used.
- **Fine-tuning both models on South African plates** would improve detection and OCR, and would remove the need for the cut-off province code fix.
- **Adding the formats of every South African province and neighbouring countries** would allow most plates seen on local roads to be validated.
- **Returning every plate in an image** instead of only the best one.
- **Re-tuning the threshold on more data** to get a more reliable value than one based on 15 images.
- **Monitoring accuracy over time.** A camera that returns `low_confidence` more often than usual can be checked for a dirty lens or faulty equipment.
- **Using a GPU** for detection and OCR to process frames in real time.
- **Storing results in a database** with the camera ID, timestamp and confidence, instead of only printing JSON.

## Engineering questions

### 1. Night-time performance
> *The system works well during the day but poorly at night. How would you investigate and improve this?*

**Investigate:**
- Split the accuracy results between night and day to measure how much worse night actually is.
- Find which stage fails. A low or missing detector confidence means the plate isn't being found; a detected plate with a low OCR confidence means it was found but not read correctly. Each points to a different solution.
- Look at the failed images themselves, to identify causes such as headlight glare, motion blur from long exposures, and noise.

**Improve:**
- **Infrared cameras or lighting.** Plates are retroreflective, so infrared makes them bright and clear at night. This is what commercial ALPR systems use, and it is the biggest single fix.
- **Image enhancement.** The system already applies CLAHE contrast boosting; denoising could also be added.
- **Train both models on night images.**
- **A separate night-time threshold**, if night readings turn out to score lower even when they are correct.

During testing, the night/rain image (07) passed at 0.99 after the switch to fast-plate-ocr, while EasyOCR had misread it. This further justifies the choice of OCR model.

### 2. OCR uncertainty (ABC12S vs ABC125)
> *The OCR sometimes reads ABC12S instead of ABC125. How could you improve the reliability of the final result?*

- **Use the plate format** *(implemented)*. In the ABC123GP format the 4th–6th characters must be digits, so an `S` in that position is corrected to `5` by `validate()`. The same applies to O/0, I/1, B/8, Z/2 and G/6.
- **Use per-character confidence** *(implemented)*. The OCR gives a probability for each character, and the least certain one sets the OCR confidence. An uncertain S/5 therefore lowers the whole score, and the plate may be rejected instead of returned wrongly.
- **Trust corrected readings less** *(implemented)*. A plate that needed correcting gets a 0.9 factor, so it needs stronger OCR confidence to pass.
- **Vote across video frames** *(future)*. A passing car is visible in several frames; read each one and return the plate most frames agree on, so a one-off misread is outvoted.

The format check cannot catch a misread that still fits the format, such as image2, where 9 was read as 0 (`MX80GHGP`). That is why the confidence threshold is still needed alongside it.

### 3. Scaling to 50 cameras
> *The system currently processes one camera. How would the architecture change for approximately 50 cameras?*

The pipeline itself (detect → OCR → validate → score) stays the same. What changes is how frames arrive and are processed:

- **Message queue.** Each camera sends frames to a queue (e.g. Redis or Kafka) instead of the program reading files, so cameras never wait for processing.
- **GPU worker pool.** Workers keep the models loaded permanently and process frames from the queue in batches, which is much faster than one at a time. More workers can be added as load grows.
- **Only useful frames are processed.** Motion detection or a vehicle detector skips empty frames, which are most of them.
- **Database storage.** Results are stored with the camera ID, timestamp and confidence; rejected readings go to a review queue.
- **Monitoring.** Each camera is checked for being online and for its rate of `low_confidence` results.

As a rough estimate, 50 cameras at 5 frames per second is 250 frames per second. That is far too much for the current one-image-at-a-time design, but realistic for batched GPU workers, especially after skipping empty frames.

### 4. Confidence
> *How did you calculate the confidence value, and how did you decide what confidence is acceptable?*

**Calculation:** `confidence = OCR confidence × format factor`

- **OCR confidence** is the probability of the *least certain* character, not the average, because one wrong character makes the whole plate wrong.
- **The format factor** is 1.0 for an exact match, 0.9 if the reading needed correcting, 0.8 for personalised plates (which can only be loosely checked) and 0 if it is not an SA plate format. A reading the system had to repair, or could not fully check, is trusted less.
- **The detector confidence is deliberately left out.** It measures whether the box is a plate, not whether the text is right, and on these SA plates it was low (0.22–0.53) even when the plate was read perfectly.

**Acceptable confidence (threshold 0.75):**
- Chosen from the test results: the highest-scoring **wrong** reading was 0.69 (image2) and the lowest-scoring **correct** reading accepted was 0.79 (image1). 0.75 sits between them.
- The threshold leans towards rejecting, because the two mistakes do not cost the same. A missed plate can be reviewed later; a wrong plate in a database (for example, a fine sent to the wrong person) causes real harm. The test results reflect this: no wrong plates were returned, at the cost of rejecting one correct reading (image3).
- **Limitation:** 15 images is a small basis. In production the threshold would be set from hundreds of labelled images, by plotting correct and wrong readings against confidence and choosing the cut-off that gives an acceptable wrong-plate rate.
