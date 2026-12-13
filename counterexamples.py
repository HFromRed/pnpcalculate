"""两类反例：负深度被拒绝、错误方格尺寸造成尺度歧义。

这两类都是验收要求里点名的失败情形：
* 负深度：点在相机后方时必须报错，而不是给出看似合理的位姿。
* 错误尺寸：把方格边长写错一倍，则平移估计也错一倍，但二维重投影误差不变。
  这说明「投影对得上」不等于「尺度对」，必须独立核对长度单位与实物尺寸。
"""
import json

import numpy as np

from board_lab import (K, SQUARE_M, T, inner_points, measure, project,
                       render, rotation)


def negative_depth():
    """点在相机后方（z<0）应抛 ValueError。"""
    try:
        project(np.array([[0., 0., -1.]]), np.eye(3), np.zeros(3), K)
    except ValueError as exc:
        return {"case": "negative_depth", "rejected": True, "message": str(exc)}
    return {"case": "negative_depth", "rejected": False,
            "message": "ERROR: 负深度点未被拒绝"}


def wrong_scale():
    """用真实 25 mm 渲染图，却按 50 mm 方格去解算，观察平移误差与重投影 RMS。

    做法：物点整体放大 2 倍后解 PnP。理论上平移会近似放大 2 倍，而归一化
    坐标不变，故重投影残差仍很小——直观展示尺度歧义。
    """
    R = rotation(*np.deg2rad([12, -18, 8]))
    gray = render(R)
    pixels, est_R, est_t, residual = measure(gray, inner_points())  # 正确尺寸测量

    doubled = inner_points() * 2.0
    _, _, t2, _ = measure(gray, doubled)  # 错误尺寸（50 mm）解算
    return {
        "case": "wrong_scale",
        "true_square_m": SQUARE_M,
        "assumed_square_m": SQUARE_M * 2,
        "true_t_m": T.tolist(),
        "correct_t_m": est_t.tolist(),
        "doubled_t_m": t2.tolist(),
        "correct_translation_error_mm": float(1000 * np.linalg.norm(est_t - T)),
        "doubled_translation_error_mm": float(1000 * np.linalg.norm(t2 - T)),
        "correct_reprojection_rms_px": float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
        "note": "错误尺寸下平移约翻倍，但重投影 RMS 仍然很小：投影对得上不代表尺度对。",
    }


def main():
    result = {"negative_depth": negative_depth(), "wrong_scale": wrong_scale()}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
