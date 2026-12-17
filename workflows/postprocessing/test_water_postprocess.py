"""Prepared tests, NOT executed. Run only after execution is authorized."""
import unittest
import numpy as np
from water_postprocess import correct_block, exterior_polygons, safe_relative
from label_ice_policy import ice_from_votes


class WaterPolicyTests(unittest.TestCase):
    def test_ice_precedence_and_exact_unchanged_land(self):
        prediction = np.array([[220,220,255,255],[65,210,50,255]], dtype='uint8')
        water = np.array([[1,1,1,1],[0,0,0,1]], dtype='uint8')
        domain = np.array([[1,0,1,0],[0,1,1,1]], dtype='uint8')
        result, counts = correct_block(prediction, water, domain)
        expected = np.array([[220,220,210,255],[65,210,50,210]], dtype='uint8')
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(prediction, [[220,220,255,255],[65,210,50,255]])
        self.assertEqual(counts['changed_pixels'], 2)
        self.assertEqual(counts['preserved_ice_pixels_220'], 2)
        self.assertEqual(counts['unchanged_model_land_pixels'], 3)

    def test_unknown_mask_is_rejected(self):
        with self.assertRaises(ValueError):
            correct_block(np.array([[255]], dtype='uint8'), np.array([[2]]), np.array([[1]]))

    def test_previously_corrected_input_is_rejected(self):
        with self.assertRaises(ValueError):
            correct_block(np.array([[210]], dtype='uint8'), np.array([[1]]), np.array([[1]]))

    def test_lake_holes_belong_to_land_domain(self):
        exterior = [(0,0),(5,0),(5,5),(0,5),(0,0)]
        lake = [(1,1),(1,2),(2,2),(2,1),(1,1)]
        polygons = list(exterior_polygons({'type':'Polygon', 'coordinates':[exterior,lake]}))
        self.assertEqual(polygons, [{'type':'Polygon', 'coordinates':[exterior]}])

    def test_output_path_must_stay_in_flat_setup_directory(self):
        self.assertEqual(str(safe_relative('B/map.tif')), 'B/map.tif')
        for value in ['../map.tif', 'B/../../map.tif', '/B/map.tif', 'B/sub/map.tif', 'C:/map.tif']:
            with self.assertRaises(ValueError):
                safe_relative(value)

    def test_label_ice_overrides_model_land_freshwater_and_ocean(self):
        prediction = np.array([[65,255,255,220]], dtype='uint8')
        water = np.array([[0,1,1,1]], dtype='uint8')
        domain = np.array([[1,1,0,0]], dtype='uint8')
        label_ice = np.array([[1,1,1,0]], dtype='uint8')
        result, counts = correct_block(prediction, water, domain, label_ice)
        np.testing.assert_array_equal(result, [[220,220,220,220]])
        self.assertEqual(counts['preserved_ice_pixels_220'], 1)
        self.assertEqual(counts['label_ice_added_pixels'], 3)
        self.assertEqual(counts['label_ice_added_water_pixels'], 2)

    def test_label_votes_align_by_class_code(self):
        votes = np.array([[[0,5]],[[4,0]],[[1,0]]], dtype='uint8')
        ice, counts = ice_from_votes(votes, ['75','220','65'])
        np.testing.assert_array_equal(ice, [[True,False]])
        self.assertEqual(counts['label_ice_pixels'], 1)

    def test_ice_ties_and_non_dominant_ice_votes_stop_processing(self):
        for votes in [np.array([[[2]],[[2]]]), np.array([[[1]],[[3]]])]:
            with self.assertRaises(ValueError):
                ice_from_votes(votes, ['220','75'])


if __name__ == '__main__':
    unittest.main()
