import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from build_wheelhouse import wheel_identity


class WheelMetadataTests(unittest.TestCase):
    def test_vendored_metadata_is_not_the_distribution(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory)/'setuptools.whl'
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('setuptools-84.2.1.dist-info/METADATA', 'Name: setuptools\nVersion: 84.2.1\n')
                archive.writestr('setuptools/_vendor/packaging-25.0.dist-info/METADATA', 'Name: packaging\nVersion: 25.0\n')
            self.assertEqual(wheel_identity(wheel), ('setuptools', '84.2.1'))

    def test_two_top_level_distributions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory)/'invalid.whl'
            with zipfile.ZipFile(wheel, 'w') as archive:
                for name in ['a', 'b']:
                    archive.writestr(f'{name}-1.dist-info/METADATA', f'Name: {name}\nVersion: 1\n')
            with self.assertRaises(ValueError):
                wheel_identity(wheel)


if __name__ == '__main__':
    unittest.main()
