# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Response decoding into chip-grid arrays (core/decode.py), all result families."""

import unittest

import _pipeline_support as sup

if sup.HAVE_NUMPY:
    import numpy as np

    from nxmndr_qgis.core.decode import (
        DecodeError,
        KIND_BOXES,
        KIND_EMBEDDINGS,
        KIND_INSTANCES,
        KIND_LABELS,
        KIND_VALUES,
        ResultDecoder,
        assign_instance_ids,
    )


def raw(arr, **meta):
    arr = np.ascontiguousarray(arr)
    md = {"payload_format": "raw", "result_type": "raw"}
    md.update(meta)
    return {"output": arr.tobytes(), "shape": arr.shape, "dtype": arr.dtype.name, "metadata": md}


@unittest.skipUnless(sup.HAVE_NUMPY, "numpy not available")
class DecodeTest(unittest.TestCase):
    def setUp(self):
        self.dec = ResultDecoder(chip_height=4, chip_width=5, unpack_bundle=sup._unpack_npz)

    def decode(self, dec=None, **resp):
        return (dec or self.dec).decode(**resp)

    def test_semantic_mask_is_a_label_map(self):
        mask = np.arange(20, dtype=np.uint16).reshape(4, 5)
        out = self.decode(**raw(mask, result_type="segmentation_mask"))
        self.assertEqual(out.kind, KIND_LABELS)
        np.testing.assert_array_equal(out.array, mask)
        self.assertEqual(out.array.dtype, np.uint16)

    def test_sam_mask_stack_and_single_mask_are_instances(self):
        stack = np.zeros((2, 4, 5), dtype=np.uint16)
        stack[0, 0, 0] = 1
        stack[1, 3, 4] = 1
        out = self.decode(**raw(stack, result_type="segmentation_mask", sam_prompt="geometry"))
        self.assertEqual(out.kind, KIND_INSTANCES)
        self.assertEqual(out.array.shape, (2, 4, 5))
        single = self.decode(**raw(stack[0], result_type="segmentation_mask", sam_prompt="text"))
        self.assertEqual(single.kind, KIND_INSTANCES)
        self.assertEqual(single.array.shape, (1, 4, 5))
        empty = self.decode(**raw(np.zeros((0, 4, 5), np.uint16), result_type="segmentation_mask", sam_prompt="none"))
        self.assertEqual((empty.kind, empty.array.shape), (KIND_INSTANCES, (0, 4, 5)))

    def test_yolo_selection_makes_a_single_mask_an_instance(self):
        dec = ResultDecoder(chip_height=4, chip_width=5, instance_model=True)
        out = self.decode(dec, **raw(np.ones((4, 5), np.uint16), result_type="segmentation_mask"))
        self.assertEqual(out.kind, KIND_INSTANCES)

    def test_classification_scores_fill_the_chip(self):
        out = self.decode(**raw(np.array([[0.1, 0.7, 0.2]], dtype=np.float32)))
        self.assertEqual(out.kind, KIND_LABELS)
        self.assertTrue((out.array == 1).all() and out.array.shape == (4, 5))

    def test_raw_spatial_outputs(self):
        vals = np.linspace(0, 1, 20, dtype=np.float32).reshape(1, 4, 5)
        out = self.decode(**raw(vals))
        self.assertEqual(out.kind, KIND_VALUES)
        np.testing.assert_array_equal(out.array, vals[0])
        logits = np.zeros((1, 3, 4, 5), np.float32)
        logits[0, 2] = 1.0
        out = self.decode(**raw(logits))
        self.assertEqual(out.kind, KIND_LABELS)
        self.assertTrue((out.array == 2).all())

    def test_npz_bundle_with_confidence_and_embeddings(self):
        mask = np.ones((4, 5), np.uint16)
        conf = np.full((4, 5), 0.75, np.float32)
        emb = np.arange(6, dtype=np.float32).reshape(1, 6)
        payload = np.frombuffer(sup.pack_npz(mask=mask, confidence=conf, embeddings=emb), np.uint8)
        out = self.decode(**raw(payload, payload_format="npz", result_type="segmentation_mask",
                                bundle_keys="confidence,embeddings,mask"))
        self.assertEqual(out.kind, KIND_LABELS)
        np.testing.assert_array_equal(out.confidence, conf)
        np.testing.assert_array_equal(out.embeddings, emb)

    def test_embeddings_only_and_boxes(self):
        emb = np.ones((1, 8, 2, 2), np.float32)
        payload = np.frombuffer(sup.pack_npz(embeddings=emb), np.uint8)
        out = self.decode(**raw(payload, payload_format="npz", result_type="embeddings", bundle_keys="embeddings"))
        self.assertEqual(out.kind, KIND_EMBEDDINGS)
        self.assertEqual(out.embeddings.shape, (1, 8, 2, 2))
        boxes = np.array([[0, 3, 1, 1, 2, 3]], np.float32)
        out = self.decode(**raw(boxes, result_type="bounding_boxes"))
        self.assertEqual(out.kind, KIND_BOXES)
        np.testing.assert_array_equal(out.boxes, boxes)

    def test_errors_are_explicit(self):
        with self.assertRaises(DecodeError):  # not chip-sized: never resized silently
            self.decode(**raw(np.zeros((2, 2), np.uint16), result_type="segmentation_mask"))
        with self.assertRaises(DecodeError):  # byte count does not match shape
            self.decode(output=b"\x00" * 3, shape=(4, 5), dtype="uint16", metadata={"payload_format": "raw"})
        with self.assertRaises(DecodeError):
            self.decode(**raw(np.zeros((4, 5), np.uint8), payload_format="bogus"))
        payload = np.frombuffer(sup.pack_npz(mask=np.ones((4, 5), np.uint16)), np.uint8)
        with self.assertRaises(DecodeError):  # a listed bundle array is missing
            self.decode(**raw(payload, payload_format="npz", bundle_keys="confidence,mask"))
        with self.assertRaises(DecodeError):  # class labels out of the uint16 range
            self.decode(**raw(np.full((4, 5), -1, np.int32)))

    def test_wire_bytes_are_little_endian(self):
        arr = np.arange(20, dtype=">u2").reshape(4, 5)
        resp = {"output": arr.astype("<u2").tobytes(), "shape": (4, 5), "dtype": "uint16",
                "metadata": {"payload_format": "raw", "result_type": "segmentation_mask"}}
        np.testing.assert_array_equal(self.decode(**resp).array, np.arange(20).reshape(4, 5))

    def test_instance_ids_are_unique_and_only_for_visible_instances(self):
        stack = np.zeros((3, 2, 2), bool)
        stack[0, 0, 0] = True
        stack[1, 1, 1] = True       # invalid pixel only
        stack[2, 0, 1] = True
        valid = np.array([[True, True], [True, False]])
        labels, nxt = assign_instance_ids(stack, valid, 7)
        np.testing.assert_array_equal(labels, [[7, 8], [0, 0]])
        self.assertEqual(nxt, 9)
        self.assertEqual(labels.dtype, np.uint32)


if __name__ == "__main__":
    unittest.main()
