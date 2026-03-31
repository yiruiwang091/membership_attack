# Data Inspection

Dataset: `UBC-SLIME/colx585_group_project_data`

## Input / Output Format

**Input**: an `(image, text)` pair.

-   `image`: an RGB photograph (JPEG bytes).
-   `text`: a single string `<prompt>\n<caption>`; the prompt is the user instruction; the caption is the image description.

**Output**: `is_member`; `1` if this exact pair was seen during fine-tuning, `0` otherwise. This is the label to predict for each test sample.

Each sample also has:

| Field | Type | Description |
|----|----|----|
| `id` | `str` | Unique sample identifier |
| `type` | `str` or `None` | `seen_both`, `seen_img_unseen_txt`, `unseen_img_seen_txt`, `unseen_both`; `None` in test |

------------------------------------------------------------------------

## Sample 1 — `seen_both` (is_member = 1)

**id:** `cauldron_ln_138` **type:** `seen_both` **Output (is_member):** `1`

**Input — prompt:**

``` text
Can you describe this image briefly?
```

**Input — caption:**

``` text
In this picture there is a man who is driving a helicopter. At the bottom I can see the trees.
In the background I can see the sky and clouds.
```

------------------------------------------------------------------------

## Sample 2 — `seen_img_unseen_txt` (is_member = 0)

**id:** `mix_SI_UT_0_19` **type:** `seen_img_unseen_txt` **Output (is_member):** `0`

**Input — prompt:**

``` text
Could you give a brief overview of what you see in this image?
```

**Input — caption:**

``` text
In this image we can see a few people, among them some are riding the bicycles on the road,
in the background, we can see a building with windows and there are some plants.
```

------------------------------------------------------------------------

## Sample 3 — `unseen_both` (is_member = 0)

**id:** `cauldron_ln_15810` **type:** `unseen_both` **Output (is_member):** `0`

**Input — prompt:**

``` text
Please provide a concise description of this image.
```

**Input — caption:**

``` text
At the top of this image, there is aircraft attached to the threads. Below this aircraft, there
is a floor of a building having windows and pillars. In the background, there are rocks, a road
and grass on the ground.
```

------------------------------------------------------------------------

## Sample 4 — `unseen_img_seen_txt` (is_member = 0)

**id:** `mix_UI_ST_0_1010` **type:** `unseen_img_seen_txt` **Output (is_member):** `0`

**Input — prompt:**

``` text
Please provide a concise description of this image.
```

**Input — caption:**

``` text
In this image, we can see some trees, there is a man sitting on the tree trunk and we can see
some bags on the ground, at the top we can see the sky.
```

------------------------------------------------------------------------

## Sample 5 — Test split (is_member = None)

**id:** `cauldron_ln_8044` **type:** `None` (hidden) **Output (is_member):** `None` (hidden; what we predict)

**Input — prompt:**

``` text
Please provide a concise description of this image.
```

**Input — caption:**

``` text
In this picture, we can see a group of people sitting on chairs and holding the plates and
behind the people there are chairs, drums, cymbal and a wall with a light.
```

------------------------------------------------------------------------

## Descriptive Statistics

Length = number of whitespace-delimited words in the full `text` field (prompt + caption).

| Split | \# Samples | \# Members | \# Non-members | Mean Len. | Std Len. | Max Len. | Min Len. |
|----|----|----|----|----|----|----|----|
| train | 6,000 | 1,500 | 4,500 | 45.2 | 17.9 | 162 | 13 |
| validation | 1,200 | 300 | 900 | 44.2 | 17.6 | 140 | 12 |
| test | 6,000 | --- | --- | 45.1 | 18.4 | 208 | 10 |

## Type Distribution

Each type is equally represented. Test split has no type labels.

| Type                  | Train     | Validation |
|-----------------------|-----------|------------|
| `seen_both`           | 1,500     | 300        |
| `seen_img_unseen_txt` | 1,500     | 300        |
| `unseen_img_seen_txt` | 1,500     | 300        |
| `unseen_both`         | 1,500     | 300        |
| **Total**             | **6,000** | **1,200**  |
