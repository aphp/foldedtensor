# Changelog

## v0.5.0.dev2 (2026-12-08)

- Fix `refold` on a tensor that has an empty dim after its folded dims, e.g. `(5, 0)` scores for 5 words and 0 labels. It now returns the padded `(6, 2, 0)` tensor, while it used to raise `cannot reshape tensor of 0 elements into shape [-1, 0]`

## v0.5.0.dev1 (2026-09-09)

- Add range expansion that returns storage indices without padding
- Preserve empty contexts and words when refolding padded layouts
- Store dimension names and tensor axes in `FoldedTensorLayout` for span pooling before the forward pass
- Keep explicit names and dimensions when recreating a tensor from a layout

## v0.4.0

- Fix `storage` torch warning
- Support numpy 2.0 and Python 3.11, 3.12 and 3.13 🎉

## v0.3.5

- Support hashing the `folded_tensor.length` field (via a UserList), which is convenient for caching
- Improve error messaging when refolding with missing dims

## v0.3.4

- Fix a data_dims access issue
- Marginally improve the speed of handling FoldedTensors in standard torch operations
- Use default torch types (e.g. `torch.float32` or `torch.torch64`)

## v0.3.3

- Handle empty inputs (e.g. `as_folded_tensor([[[], []], [[]]])`) by returning an empty tensor
- Correctly bubble errors when converting inputs with varying deepness (e.g. `as_folded_tensor([1, [2, 3]])`)

## v0.3.2

- Allow to use `as_folded_tensor` with no args, as a simple padding function

## v0.3.1

- Enable sharing FoldedTensor instances in a multiprocessing + cuda context by autocloning the indexer before fork-pickling an instance
- Distribute arm64 wheels for macOS

## v0.3.0

- Allow dims after last foldable dim during list conversion (e.g. embeddings)

## v0.2.2

- Github release :octocat:
- Fix backpropagation when refolding

## v0.2.1

- Improve performance by computing the new "padded to flattened" indexer only (and not the previous one) when refolding

## v0.2.0

- Remove C++ torch dependency in favor of Numpy due to lack of torch ABI backward/forward compatibility, making the pre-built wheels unusable in most cases
- Require dtype to be specified when creating a FoldedTensor from a nested list

## v0.1.0

Inception ! :tada:

- Support for arbitrary numbers of nested dimensions
- No computational overhead when dealing with already padded tensors
- Dynamic re-padding (or refolding) of data based on stored inner lengths
- Automatic mask generation and updating whenever the tensor is refolded
- C++ optimized code for fast data loading from Python lists and refolding
- Flexibility in data representation, making it easy to switch between different layouts when needed
