# Decisions

## Fixed, group-aware split

The split is made once by `src/data/splits.py` and saved to `splits.json`, and an existing file is never overwritten. Training and evaluation read the same file, so the test images are known and held out. It splits by patient id rather than by file, and stratifies by hospital and TB label so each part has a similar mix. This dataset has one image per id, so grouping changes nothing today. The file used for the reported results is tracked as `splits.json`, and the same data and seed recreate it.

## Fixed epoch budget, best checkpoint by validation loss

Both models train for 30 epochs with no early stopping, so neither gets more training than the other by chance. The checkpoint with the lowest validation loss is the one that gets scored, not the last epoch.

## Test set used only at the end

The test set is not used to pick epochs, settings or checkpoints. Each model's chosen checkpoint is scored on it after training.

## SegNet output head

SegNet's last decoder layer ended in batch norm and ReLU, so its logits could never be negative and it could not predict background with confidence. The symptom was a validation loss that stayed far higher than UNet's although the overlap scores were similar. A forward pass confirmed that no output was below zero. The last layer is now a plain convolution, and a test checks that logits can be negative.

## Resize before augmenting

The source images are large, from about 1,200 to 4,900 pixels per side. Flipping and rotating them at full size made data loading slow, so they are resized to 256x256 first. Images are rotated with bilinear interpolation and masks with nearest, so masks stay binary.
