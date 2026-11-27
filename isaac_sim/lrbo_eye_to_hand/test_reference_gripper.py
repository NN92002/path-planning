import hashlib
from pathlib import Path
import unittest
import numpy as np
from edge_tip_path import URDFModel
from reference_gripper import GRIPPER_STIFFNESS,GRIPPER_DAMPING

def legacy_pad_model():
    """Original 35-degree bevel fixture for historical 45-degree path tests.

    Active cloth lift/orbit tests continue to use the current URDF and fat pad.
    """
    model=URDFModel(Path(__file__).parent.parent/'ur5e_robotiq_2f140.urdf')
    for name in ['robotiq_left_inner_finger_pad','robotiq_right_inner_finger_pad']:
        for kind in ['visual','collision']:
            model.links[name].find(kind+'/geometry/mesh').set('filename','meshes/griper-base.STL')
    return model


class ReferenceGripperTests(unittest.TestCase):
    def test_fat_mesh_and_original_pad_installation(self):
        folder=Path(__file__).parent.parent
        mesh=folder/'meshes/finger-fat.STL'
        self.assertEqual(hashlib.sha256(mesh.read_bytes()).hexdigest(),
                         '8ec2f23ee6863f5daa8c81a6511e011c2670b2b29093552dc7f7eb4b947da30c')
        model=URDFModel(folder/'ur5e_robotiq_2f140.urdf')
        for name in ['robotiq_left_inner_finger_pad','robotiq_right_inner_finger_pad']:
            for kind in ['visual','collision']:
                node=model.links[name].find(kind)
                self.assertIsNone(node.find('geometry/box'))
                shape=node.find('geometry/mesh')
                self.assertEqual((folder/shape.get('filename')).resolve(),mesh.resolve())
                np.testing.assert_allclose(np.fromstring(shape.get('scale'),sep=' '),[.001]*3)
                np.testing.assert_allclose(model.origin(node)[:3,3],[-.017267157,-.042565402,-.007962588])
                np.testing.assert_allclose(model.origin(node)[:3,:3],np.eye(3))
        self.assertEqual((GRIPPER_STIFFNESS,GRIPPER_DAMPING),(3500.,160.))

if __name__=='__main__':unittest.main()
