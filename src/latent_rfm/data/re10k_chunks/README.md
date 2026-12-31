# RealEstate10K chunk format

Training and validation read RealEstate10K from the `.torch` shards written by
`preprocess/convert_re10k_to_chunks.py`:

```
<root>/train/*.torch
<root>/test/*.torch
```

The converter writes one shard per input shard. It drops clips with 50 frames or fewer,
subsamples the others to at most 150 equidistant frames and converts the camera poses from
world-to-camera to camera-to-world.

A shard is a list of clips (`torch.load` returns a `list` of `dict`). A clip with `N` frames has

- `key`: the clip id (string);
- `images`: a list of `N` uint8 tensors, each holding the bytes of one JPEG;
- `cameras`: float32 tensor of shape `(N, 18)`: `cameras[i, :4]` are the intrinsics
  `[fx, fy, cx, cy]` divided by the image width (`fx`, `cx`) and height (`fy`, `cy`),
  `cameras[i, 4:6]` is unused and `cameras[i, 6:]` is the camera-to-world matrix
  `c2w[:3, :4]`, flattened row by row;
- `url`, `timestamps`: copied from the source shards, not used.

`RE10KChunkDatasetImage(<root>, split, seq_lens)` (`re10k_chunks_dataset_img.py`) returns
samples with the keys `processed_images`, `poses_c2w`, `scene`, `sequence_idx` and `K`.
`split="train"` uses every clip; `split="test"` is the validation set of the training loop and
uses the first 50 clips of `<root>/test`, sorted by clip id.

On first use the dataset reads every shard once to list all frames and stores the list in
`<root>/<split>/.re10k_chunk_index_cache.pt`; it is rebuilt when the shard files change.
