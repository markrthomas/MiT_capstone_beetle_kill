from eval_metrics import box_iou, compose_label, compute_metrics


def test_compose_label_tree_damage():
    assert compose_label("Spruce", "HD", "tree_damage") == "spruce_hd"


def test_box_iou_partial_overlap():
    # Intersection=25, Union=175
    assert box_iou([0, 0, 10, 10], [5, 5, 15, 15]) == 25.0 / 175.0


def test_compute_metrics_counts_tp_fp_fn():
    gt_by_image = {
        "img_a.jpg": [
            {"label_name": "spruce_hd", "bbox_xyxy": [0.0, 0.0, 10.0, 10.0]},
            {"label_name": "spruce_hd", "bbox_xyxy": [20.0, 20.0, 30.0, 30.0]},
        ]
    }
    pred_by_image = {
        "img_a.jpg": [
            {"label_name": "spruce_hd", "bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "score": 0.9},
            {"label_name": "spruce_hd", "bbox_xyxy": [100.0, 100.0, 110.0, 110.0], "score": 0.8},
        ]
    }

    per_class, overall = compute_metrics(gt_by_image, pred_by_image, iou_threshold=0.5)

    assert per_class["spruce_hd"]["tp"] == 1
    assert per_class["spruce_hd"]["fp"] == 1
    assert per_class["spruce_hd"]["fn"] == 1
    assert overall["tp"] == 1
    assert overall["fp"] == 1
    assert overall["fn"] == 1
