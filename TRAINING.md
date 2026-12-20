# Training reference

This repository includes the training objectives of HourGlass, for text-to-speech and for speech recognition, and a small example that fine-tunes the model on either task.

- `training_hourglass.py`: the masked-diffusion objective of Stage 1, the text-to-speech pretraining (`tts_loss`, `sample_tts_masking`, `TTSObjectiveConfig`), and the core of the recognition objective of Stage 2, the joint text-to-speech and recognition training (`asr_loss`, `sample_asr_masking`, `ASRObjectiveConfig`). It needs only PyTorch; the model is passed in.
- `train_tts.py`: a fine-tuning example built on it, for text-to-speech or (with `--task asr`) speech recognition, in one process on one device.

## The text-to-speech objective

A training row is a transcript and a grid of audio codec tokens, 16 per 80 ms frame (one per codec level). The model learns to fill in hidden tokens. For each row:

1. A group of codec levels is drawn, each with probability 0.5. The coarse group predicts levels 0-7 while levels 8-15 are hidden over the frames to predict; the fine group predicts levels 8-15 with levels 0-7 given. Generation fills the coarse group first and then the fine group.
2. With probability 0.1 the row does not see its transcript, and then has no voice reference either. This trains the unguided branch of classifier-free guidance.
3. The first frames stay clean as the voice reference: a share of the clip drawn uniformly from 0 to 0.3, raised to 25 frames (2 seconds) where the clip still leaves 13 frames to predict. A row made of another recording of the same speaker followed by the clip gives its own boundary instead (`prompt_len`); with the continuation setting, its reference then also takes a clean start of the clip.
4. A mask ratio t is drawn uniformly from 0 to 1, and each token of the predicted levels in the frames to predict is hidden with probability t.

The loss is the cross-entropy over the hidden tokens, each weighted by its codec level (7, 4, 3, 2, 2 and 2 for levels 0-5, 1 for levels 6-15) and by 1/t, divided by the summed weights. Zero-shot voice cloning is learned as masked infilling, as in F5-TTS. The reference share, the mask ratio range and the drop rate follow OmniVoice's training recipe, and the 1/t weighting follows LLaDA.

```python
from training_hourglass import tts_loss

out = tts_loss(model, codes, text_ids, code_lengths, text_lengths)  # Stage 1 settings by default
out.loss.backward()
```

`model` is the `HourGlassModel` of this repository, `codes` (B, T, 16) are the clips' codec tokens, `text_ids` (B, S) are their transcripts' token ids without special tokens (the model adds its own), and `code_lengths` and `text_lengths` give each row's real frames and tokens. For a row that brings another recording as its reference, `codes` and `text_ids` hold that recording first, and `prompt_len` gives its frames. To pool several batches into one optimizer step, use `sum(out.ce_sum) / sum(out.weight_sum)`.

## The recognition objective

The same model transcribes speech by filling in the transcript instead of the audio. A recognition row is a clip and its transcript: the clip's codec tokens stay clean at every level, every frame is marked as one being predicted, and the transcript is never dropped. For each row:

1. The transcript part of the sequence becomes `ceil(0.45 * frames) + 10` slots (the model's `asr_slot_a` and `asr_slot_b`; about 5.6 slots per second of audio, plus 10): the transcript's tokens, then EOS up to the last slot. BOS before the slots, and EOS and the audio boundary token after them, are never masked. Recognition decodes the same layout with every slot masked.
2. A mask ratio t is drawn uniformly from 0 to 1 (at least 1e-4), and each slot is masked with probability t: it then holds the text mask token (`text_mask_id`, 5).

The loss is the text cross-entropy over the masked slots, EOS slots included, each weighted by 1/t, divided by the summed weights and multiplied by the text loss weight (2.835 in Stage 2). The text logits are read where the transcript leaves the fourth stage of the hourglass (`asr_exit_stage` 3, the later 160 ms stage, which ends at Transformer block 28 of 32), through the exit norm and the transposed text embedding table. Training on the EOS that fills the slots follows LLaDA's supervised fine-tuning.

```python
from training_hourglass import asr_loss

out = asr_loss(model, codes, text_ids, code_lengths, text_lengths)  # Stage 2 settings by default
out.loss.backward()
```

The arguments are those of `tts_loss`, for clips without another recording as reference. Batches are pooled as for `tts_loss`.

Stage 2 trained recognition and text-to-speech rows together and added further terms to its recognition rows: audio condition dropout, token SpecAugment, an SSL term on the masked audio tokens, the iterative self-correction of MDM-ASR (a second pass reads the transcript with the first pass's predictions in its masked slots, masks the slots again at a new ratio, and is trained against the transcript there) and an unlikelihood term (at each masked slot, it lowers the probability of the visible transcript tokens next to it, unless one of them is the slot's own target). `asr_loss` is the core term.

## The fine-tuning example

`train_tts.py` fine-tunes the model on your own recordings, by default on text-to-speech. For text-to-speech, the start of each clip is its voice reference, drawn as in step 3.

1. Install the packages of the quick start in the model card, and get the two files: `hf download slpr-lab/HourGlass-8B train_tts.py training_hourglass.py --local-dir hourglass-train`. Run the next steps in that folder.
2. Write a JSON Lines file with one clip per line: `{"audio": "clips/0001.wav", "text": "What is said in the clip."}`. A relative path is read from the file's folder.
3. Run `python train_tts.py --data my-clips/train.jsonl --output-dir hourglass-finetuned`.

The script encodes each clip with the processor's codec, tokenizes its transcript, and trains with the objective and optimizer settings below and a linear warmup. At the end `save_pretrained` writes a folder that loads like this repository; the processor is unchanged:

```python
model = AutoModel.from_pretrained("hourglass-finetuned", trust_remote_code=True, dtype=torch.bfloat16).to("cuda")
processor = AutoProcessor.from_pretrained("slpr-lab/HourGlass-8B", trust_remote_code=True)
```

| Option | Default | What it does |
|---|---|---|
| `--data` | required | The JSON Lines file of clips. |
| `--task` | `tts` | `tts` trains text-to-speech with `tts_loss`; `asr` trains speech recognition with `asr_loss`. |
| `--output-dir` | required | Where the trained weights are saved. |
| `--model` | `slpr-lab/HourGlass-8B` | Hub id or local folder of the model. |
| `--processor` | the `--model` value | Hub id or local folder of the processor; give `slpr-lab/HourGlass-8B` when `--model` is a fine-tuned output folder. |
| `--lr` | 1e-5 | Peak learning rate. |
| `--steps` | 1000 | Optimizer steps. |
| `--batch-size` | 4 | Clips per step. |
| `--warmup` | 100 | Steps of linear warmup. |
| `--train-blocks` | 4 | Trains the last N Transformer blocks and the output heads; -1 trains every parameter but the text embedding table. |
| `--dtype` | float32 | The dtype of the weights and the optimizer state. With float32 on CUDA the forward pass runs under bfloat16 autocast; bfloat16 weights can round away small updates. |
| `--device` | `cuda` when available, else `cpu` | Where the model and the codec run. |
| `--max-seconds` | 30 | Longer clips are skipped. |
| `--seed` | 0 | Seeds the clip order and the masks. |

Training the last 4 blocks and the heads with float32 weights and optimizer state and bfloat16 computation (the default) ran on one 96 GB GPU.

With `--task asr` each clip becomes a recognition row of `asr_loss`; a clip whose transcript does not fit its slots is skipped. `--train-blocks N` then trains the last N blocks up to the recognition exit (blocks 25 to 28 by default) and the norm of the recognition read-out. The output folder loads as the text-to-speech one does, and `model.transcribe(processor, ...)` reads it.

### Objective

The example trains text-to-speech with the defaults of `TTSObjectiveConfig`.

| Setting | Value |
|---|---|
| Coarse-group probability | 0.5 |
| Coarse levels (`stage_split`) | levels 0-7 |
| Transcript drop (no transcript, no reference) | 0.1 |
| In-clip reference share | uniform in [0, 0.3] |
| Reference floor | 25 frames, leaving at least 13 frames to predict |
| Mask ratio t | uniform in [0, 1] |
| Cell weight | level weight times 1/t (t at least 1e-4) |
| Level weights | 7, 4, 3, 2, 2, 2 for levels 0-5; 1 for levels 6-15 |
| References | the start of the clip |
| Continuation | off |
| Text | the clip's transcript |

### Optimization

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas 0.9 and 0.999, epsilon 1e-8 |
| Peak learning rate | `--lr`, 1e-5 by default |
| Weight decay | 0.1 on parameters with two or more dimensions; none on norms, biases and gates |
| Gradient clipping | global norm 1.0 |
| Weight average | none |
