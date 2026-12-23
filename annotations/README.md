# AudioSet annotations

One file is one clip annotated by one annotator.

| Folder | Content |
|---|---|
| `audioset_main/` | First annotations of the 95 evaluation clips. These are the evaluation references. |
| `audioset_check/` | Second annotations of 18 of these clips, by a different annotator. Used only to measure agreement. |
| `audioset_pseudo/` | Pseudo-labels of the AudioSet training and validation clips (`{train,val}.jsonl`): onsets of the released ADTOF model in the five classes, one clip per line. |

## Format

Tab-separated text, UTF-8.

```
# drumryde_annotation	1
# clip	QbATwkJeuHg_20
# annotator	A2
# role	main
# duration	10.000
# full_listen	yes
# note	
1.234	BD
1.234	HH
2.000	SD	SS
U	3.500	4.200
```

| Line | Meaning |
|---|---|
| `# annotator` | `A1`, `A2`, or `A3` |
| `# role` | `main` (first annotation) or `check` (second annotation) |
| `# duration` | Clip length in seconds |
| `# full_listen` | `yes` if the annotator listened to the whole clip again to check for missed hits |
| `seconds<TAB>class` | One hit. Simultaneous hits of two instruments are two lines. |
| `seconds<TAB>class<TAB>mark` | Optional mark: `SS` cross stick and `CLP` clap (both `SD`), `RB` ride bell (`CY`) |
| `U<TAB>start<TAB>end` | Uncertain region in seconds |

Classes: `BD` bass drum, `SD` snare drum, `TT` tom, `HH` hi-hat, `CY` cymbal (including ride), `OTHER` other percussion,
`UNK` a hit whose instrument could not be identified.

## Use in scoring

- An uncertain region is a region where hits cannot be counted or their presence cannot be judged. References and
  predictions inside it are excluded. No hit is annotated inside an uncertain region.
- `OTHER` and `UNK` are not references. A prediction at such a hit counts as a false positive.
- Marked hits (`SS`, `CLP`, `RB`) are scored as their class.
