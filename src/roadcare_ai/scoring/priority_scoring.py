from typing import Dict, List, Any


CLASS_WEIGHTS = {
    "D00": 0.55,  # Longitudinal crack
    "D10": 0.50,  # Transverse crack
    "D20": 0.80,  # Alligator crack
    "D40": 1.00,  # Pothole
}

CLASS_DISPLAY_NAMES = {
    "D00": "Longitudinal crack",
    "D10": "Transverse crack",
    "D20": "Alligator crack",
    "D40": "Pothole",
}


def get_damage_code(class_name: str) -> str:
    class_name = class_name.strip()

    if class_name.startswith("D00"):
        return "D00"
    if class_name.startswith("D10"):
        return "D10"
    if class_name.startswith("D20"):
        return "D20"
    if class_name.startswith("D40"):
        return "D40"

    return class_name


def priority_from_score(score: float) -> str:
    if score >= 0.75:
        return "Critical"
    if score >= 0.50:
        return "High"
    if score >= 0.25:
        return "Medium"
    if score > 0:
        return "Low"
    return "No damage"


def recommendation_from_priority(priority: str) -> str:
    recommendations = {
        "Critical": "Immediate repair recommended. Road section should be inspected urgently.",
        "High": "Schedule maintenance soon. Damage may worsen with traffic and rain.",
        "Medium": "Monitor and plan repair in the next maintenance cycle.",
        "Low": "Minor visible damage. Routine monitoring is sufficient.",
        "No damage": "No visible road damage detected in the uploaded image.",
    }

    return recommendations.get(priority, "Review required.")


def bbox_area_ratio(bbox: List[float], image_width: int, image_height: int) -> float:
    if not bbox or len(bbox) != 4:
        return 0.0

    x1, y1, x2, y2 = bbox
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)

    image_area = max(1.0, float(image_width * image_height))
    return float((box_w * box_h) / image_area)


def score_single_detection(
    class_name: str,
    confidence: float,
    bbox: List[float],
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    damage_code = get_damage_code(class_name)
    damage_weight = CLASS_WEIGHTS.get(damage_code, 0.40)

    area_ratio = bbox_area_ratio(bbox, image_width, image_height)

    # Area score becomes 1.0 when damage occupies 8% or more of the image.
    area_score = min(area_ratio / 0.08, 1.0)

    # Confidence controls reliability, area controls visual severity.
    score = damage_weight * ((0.70 * confidence) + (0.30 * area_score))
    score = min(score, 1.0)

    priority = priority_from_score(score)

    return {
        "damage_code": damage_code,
        "damage_name": CLASS_DISPLAY_NAMES.get(damage_code, class_name),
        "class_name": class_name,
        "confidence": round(float(confidence), 4),
        "area_ratio": round(float(area_ratio), 6),
        "severity_score": round(float(score), 4),
        "priority": priority,
        "bbox": [round(float(v), 2) for v in bbox],
    }


def score_detections(
    detections: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    if not detections:
        return {
            "overall_score": 0.0,
            "overall_priority": "No damage",
            "recommendation": recommendation_from_priority("No damage"),
            "damage_count": 0,
            "items": [],
        }

    scored_items = []

    for det in detections:
        item = score_single_detection(
            class_name=det["class_name"],
            confidence=det["confidence"],
            bbox=det["bbox"],
            image_width=image_width,
            image_height=image_height,
        )
        scored_items.append(item)

    # Combine multiple damages. More damages increase urgency.
    total_score = sum(item["severity_score"] for item in scored_items)
    overall_score = min(total_score, 1.0)

    overall_priority = priority_from_score(overall_score)

    return {
        "overall_score": round(float(overall_score), 4),
        "overall_priority": overall_priority,
        "recommendation": recommendation_from_priority(overall_priority),
        "damage_count": len(scored_items),
        "items": scored_items,
    }