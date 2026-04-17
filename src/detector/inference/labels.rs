use tracing::warn;

const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

pub(super) fn class_label(class_id: usize) -> String {
    if let Some(name) = COCO_CLASSES.get(class_id) {
        (*name).to_string()
    } else {
        format!("class_{class_id}")
    }
}

pub(super) fn resolve_target_class_ids(labels: &[String]) -> Option<Vec<usize>> {
    if labels.is_empty() {
        return None;
    }

    let mut ids: Vec<usize> = Vec::new();
    for label in labels {
        let normalized = label.trim();
        if normalized.is_empty() {
            continue;
        }

        if let Some(class_id) = class_id_for_label(normalized) {
            if !ids.contains(&class_id) {
                ids.push(class_id);
            }
        } else {
            warn!(
                "target label '{}' is not in COCO classes and will be ignored",
                label
            );
        }
    }

    if ids.is_empty() { None } else { Some(ids) }
}

fn class_id_for_label(name: &str) -> Option<usize> {
    COCO_CLASSES
        .iter()
        .position(|candidate| candidate.eq_ignore_ascii_case(name))
}
