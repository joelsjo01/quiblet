import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from transformers import CLIPConfig, CLIPModel, CLIPImageProcessorPil

from quiblet.cases import read_json
from quiblet.vision import (VisionTargetPair, load_clip_state, parse_binary, prompt_average,
                           split_images, strip_vision_prefix, vision_block)


def image_rows(count, start=0):
    rows = np.zeros((count, 3074), dtype=np.uint8)
    for index, row in enumerate(rows):
        row[1] = index % 100
        row[2:6] = np.frombuffer((start + index).to_bytes(4, "big"), dtype=np.uint8)
    return rows


def relation(test, other, judgment=1):
    return {"TestID": str(test), "TrainID": str(other), "Judgment": str(judgment)}


def test_binary_channel_order_size_and_labels():
    rows = image_rows(2)
    rows[0, 2:1026] = 11
    rows[0, 1026:2050] = 22
    rows[0, 2050:] = 33
    parsed = parse_binary(rows.tobytes(), 2)
    assert parsed[0, 2:].reshape(3, 32, 32)[:, 0, 0].tolist() == [11, 22, 33]
    with pytest.raises(ValueError, match="size"):
        parse_binary(rows.tobytes()[:-1], 2)
    rows[0, 1] = 100
    with pytest.raises(ValueError, match="labels"):
        parse_binary(rows.tobytes(), 2)


def test_all_published_relations_and_exact_pixels_group_before_exclusion():
    train, test = image_rows(3), image_rows(40, 100)
    test[2, 2:] = train[1, 2:]
    test[6, 2:] = test[5, 2:]
    before = test.copy()
    partitions, audit = split_images(train, test, [relation(0, 0, 2)],
                                    [relation(1, 0), relation(3, 4)], "fixed-seed")
    records = {row["index"]: (name, row) for name, rows in partitions.items() for row in rows}
    assert set(records) == set(range(3, 40))
    assert records[3][0] == records[4][0]
    assert records[3][1]["group"] == records[4][1]["group"]
    assert records[5][0] == records[6][0]
    assert records[5][1]["group"] == records[6][1]["group"]
    assert audit["excluded_train_related_test_images"] == 3
    assert audit["judgments_grouped"] == [0, 1, 2]
    assert np.array_equal(test, before)
    assert not ({r["group"] for r in partitions["discovery"]} & {r["group"] for r in partitions["check"]})
    assert split_images(train, test, [relation(0, 0, 2)], [relation(3, 4), relation(1, 0)], "fixed-seed")[0] == partitions


@pytest.mark.parametrize("bad", [relation(-1, 0), relation(0, 99), relation(0, 0, 3)])
def test_bad_duplicate_metadata_fails(bad):
    with pytest.raises(ValueError, match="duplicate relation"):
        split_images(image_rows(2), image_rows(40, 100), [bad], [], "seed")


def test_published_head_configuration_has_stable_label_order_and_templates():
    config = read_json(Path(__file__).resolve().parents[1] / "configs/clip_cifar100.json")
    assert len(config["class_names"]) == len(set(config["class_names"])) == 100
    assert config["class_names"][26] == "cra"
    assert len(config["templates"]) == 18
    assert config["templates"][:2] == ["a photo of a {c}.", "a blurry photo of a {c}."]
    assert config["templates"][-1] == "a photo of the big {c}."


def test_prompt_mean_normalizes_each_embedding_before_averaging():
    result = prompt_average(torch.tensor([[4.0, 0.0], [0.0, 1.0]]))
    torch.testing.assert_close(result, torch.tensor([2 ** -0.5, 2 ** -0.5]))


def test_pil_preprocessing_matches_declared_bicubic_and_normalization(tmp_path):
    pixels = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    image = Image.fromarray(pixels)
    # Exercise the actual historical preprocessor schema, including integer sizes.
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "crop_size": 224, "do_center_crop": True, "do_normalize": True, "do_resize": True,
        "feature_extractor_type": "CLIPFeatureExtractor", "resample": 3, "size": 224,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }))
    processor = CLIPImageProcessorPil.from_pretrained(tmp_path, local_files_only=True)
    actual = processor(images=[image], return_tensors="pt")["pixel_values"][0]
    resized = np.asarray(image.resize((224, 224), resample=Image.Resampling.BICUBIC)).astype(np.float32) / 255
    expected = (resized - np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32))
    expected /= np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    torch.testing.assert_close(actual, torch.from_numpy(expected.transpose(2, 0, 1)), atol=1e-6, rtol=0)


def tiny_clip():
    return CLIPModel(CLIPConfig(
        text_config={"vocab_size": 32, "hidden_size": 8, "intermediate_size": 16,
                     "num_hidden_layers": 1, "num_attention_heads": 2, "max_position_embeddings": 8},
        vision_config={"image_size": 32, "patch_size": 16, "hidden_size": 8,
                       "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2},
        projection_dim=4,
    ))


def test_historical_positions_and_vision_prefix_load_with_current_architecture():
    model = tiny_clip()
    state = copy.deepcopy(model.state_dict())
    state["text_model.embeddings.position_ids"] = torch.arange(8).unsqueeze(0)
    state["vision_model.embeddings.position_ids"] = torch.arange(5).unsqueeze(0)
    load_clip_state(model, state)
    vision = strip_vision_prefix({name: value for name, value in state.items()
                                 if name.startswith("vision_model.") and not name.endswith("position_ids")})
    model.vision_model.load_state_dict(vision, strict=True)
    state["vision_model.embeddings.position_ids"] = torch.arange(4).unsqueeze(0)
    with pytest.raises(ValueError, match="positions"):
        load_clip_state(model, state)
    with pytest.raises(ValueError, match="only vision_model"):
        strip_vision_prefix({"text_model.weight": torch.ones(1)})


def test_block_edits_leave_frozen_tensors_out_and_endpoints_untouched():
    pair = VisionTargetPair.__new__(VisionTargetPair)
    pair.blocks = ["layer.0", "embeddings", "normalization"]
    pair.reference = {"encoder.layers.0.weight": torch.zeros(2), "post_layernorm.weight": torch.zeros(2)}
    pair.updated = {name: torch.ones(2) for name in pair.reference}
    result = pair.materialize({"kind": "weights", "alpha": 0.5, "blocks": {"layer.0": 0}})
    assert torch.equal(result["encoder.layers.0.weight"], torch.zeros(2))
    assert torch.equal(result["post_layernorm.weight"], torch.full((2,), 0.5))
    assert all(torch.equal(value, torch.ones(2)) for value in pair.updated.values())
    assert vision_block("embeddings.patch_embedding.weight") == "embeddings"
    with pytest.raises(ValueError, match="Unrecognized vision"):
        vision_block("visual_projection.weight")


def test_vision_receipts_validate_current_root_and_derived_bytes(tmp_path):
    pair = VisionTargetPair.__new__(VisionTargetPair)
    pair.directory = tmp_path
    pair.config = {"models": {}}
    (tmp_path / "test.bin").write_bytes(b"pixels")
    checksum = hashlib.sha256(b"pixels").hexdigest()
    pair.manifest = {"acquisition": [], "derived_sha256": {"test.bin": checksum}}
    pair._verify_artifacts()
    (tmp_path / "test.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Derived image bytes"):
        pair._verify_artifacts()
