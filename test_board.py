import unittest

import cv2
import numpy as np

from board_lab import K, T, inner_points, measure, project, quaternion, render, rotation, transform


class GeometryTests(unittest.TestCase):
    def test_coordinates_and_pose(self):
        p = inner_points()
        R = rotation(.21,-.31,.14)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.)
        q = quaternion(R)
        self.assertAlmostEqual(np.linalg.norm(q), 1.)
        w, x, y, z = q
        cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        np.testing.assert_allclose(np.eye(3)+2*w*cross+2*cross@cross,R,atol=1e-12)
        np.testing.assert_allclose((transform(p,R,T)-T)@R, p, atol=1e-12)
        uv, _ = cv2.projectPoints(p, cv2.Rodrigues(R)[0], T, K, None)
        np.testing.assert_allclose(project(p,R,T,K), uv.reshape(-1,2), atol=1e-9)
        corners, recovered_R, t, residual = measure(render(R), p)
        self.assertEqual(corners.shape,(54,2))
        self.assertLess(np.linalg.norm(t-T), .003)
        self.assertLess(np.linalg.norm(cv2.Rodrigues(recovered_R@R.T)[0]), .02)
        self.assertLess(np.sqrt((residual**2).sum(axis=1).mean()), .5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            project([[0,0,-1]],np.eye(3),np.zeros(3),K)
        with self.assertRaises(ValueError):
            measure(np.zeros((640,960),np.uint8),inner_points())
        np.testing.assert_array_equal(quaternion(np.eye(3)),[1,0,0,0])


if __name__ == "__main__":
    unittest.main()
