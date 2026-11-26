import hashlib
from pathlib import Path
import unittest
import numpy as np
from edge_tip_path import URDFModel
from reference_gripper import GRIPPER_STIFFNESS,GRIPPER_DAMPING

class ReferenceGripperTests(unittest.TestCase):
    def test_exact_reference_mesh_and_pad_installation(self):
        folder=Path(__file__).parent.parent
        mesh=folder/'meshes/griper-base.STL'
        self.assertEqual(hashlib.sha256(mesh.read_bytes()).hexdigest(),
                         '14d67afb721fe3e4927cc4ab670fc020112a22e455594d15b8abf201dfa8e169')
        model=URDFModel(folder/'ur5e_robotiq_2f140.urdf')
        for name in ['robotiq_left_inner_finger_pad','robotiq_right_inner_finger_pad']:
            for kind in ['visual','collision']:
                node=model.links[name].find(kind)
                self.assertIsNone(node.find('geometry/box'))
                shape=node.find('geometry/mesh')
                self.assertEqual((folder/shape.get('filename')).resolve(),mesh.resolve())
                np.testing.assert_allclose(np.fromstring(shape.get('scale'),sep=' '),[.001]*3)
                np.testing.assert_allclose(model.origin(node)[:3,3],[-.017267157,-.042565402,-.007962588])
        self.assertEqual((GRIPPER_STIFFNESS,GRIPPER_DAMPING),(3500.,160.))

if __name__=='__main__':unittest.main()
