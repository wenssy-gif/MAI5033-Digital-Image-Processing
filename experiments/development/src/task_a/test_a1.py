"""Small regression suite for A1's numerical, temporal and file-safety contracts."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from a1 import (LuminanceEnhancer, classify_statistics, frame_statistics,
                gray_statistics, illumination_score, process_video,
                sha256, synthetic_low_light)


class A1Tests(unittest.TestCase):
    def setUp(self):
        self.detector={"threshold":70,"ambiguity_margin":.08,"minimum_agreement":.7}
        self.config={"detector":self.detector,"enhancement":{"method":"gamma","parameter":.6}}

    def test_histogram_statistics_match_independent_numpy_calculations(self):
        rng=np.random.default_rng(5033)
        for shape in [(11,13),(12,14)]:
            image=rng.integers(0,256,shape,dtype=np.uint8)
            s,h=gray_statistics(image)
            self.assertEqual(int(h.sum()),image.size)
            self.assertAlmostEqual(s["mean"],float(image.mean()))
            self.assertEqual(s["median"],float(np.median(image)))
            self.assertAlmostEqual(s["stddev"],float(image.std()))
            self.assertAlmostEqual(s["dark_pct"],float(np.mean(image<50)*100))
            self.assertAlmostEqual(s["highlight_pct"],float(np.mean(image>=250)*100))

    def test_gamma_brightens_without_overflow_and_preserves_order(self):
        gray=np.tile(np.arange(256,dtype=np.uint8),(16,1))
        image=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        for gamma in [.6,.75,.9]:
            out=LuminanceEnhancer("gamma",gamma).apply(image)
            self.assertTrue(np.all(out[:,:,0]>=gray))
            self.assertTrue(np.all(np.diff(out[0,:,0].astype(int))>=0))
            self.assertEqual(int(out[0,0,0]),0)
            self.assertEqual(int(out[0,-1,0]),255)

    def test_additive_saturates_instead_of_wrapping_uint8(self):
        frame=np.full((32,32,3),240,np.uint8)
        out=LuminanceEnhancer("additive",60).apply(frame)
        self.assertTrue(np.all(out==255))

    def test_none_is_exact_and_does_not_alias_the_input(self):
        frame=np.random.default_rng(1).integers(0,256,(20,30,3),dtype=np.uint8)
        out=LuminanceEnhancer("none").apply(frame)
        np.testing.assert_array_equal(frame,out)
        out[:]=0
        self.assertTrue(np.any(frame!=0))

    def test_unchanged_reference_has_zero_quality_error(self):
        # Regression: grayscale and YCrCb Y can differ by rounding.
        # The experiment must compare outputs and references in the same space.
        from a1_experiments import run_metrics
        frame=np.random.default_rng(5033).integers(0,256,(40,60,3),dtype=np.uint8)
        sample={"frame":1,"time_seconds":0.,"split":"evaluation","image":frame}
        with tempfile.TemporaryDirectory() as directory:
            rows=run_metrics([sample],[{"id":"genuine_day"}],{"none":("none",1.)},
                             {"seed":5033},Path(directory),"evaluation")
        self.assertEqual(rows[0]["luma_rmse_to_reference"],0.)
        self.assertEqual(rows[0]["gradient_mae_to_reference"],0.)

    def test_temporal_aggregation_resists_one_dark_foreground_frame(self):
        stats=[frame_statistics(np.full((32,32,3),v,np.uint8))[0] for v in [140,145,15,150,140]]
        self.assertEqual(classify_statistics(stats,self.detector)["label"],"day")
        dark=[frame_statistics(np.full((32,32,3),20,np.uint8))[0]]*5
        self.assertEqual(classify_statistics(dark,self.detector)["label"],"night")

    def test_conflicting_samples_are_flagged(self):
        stats=[frame_statistics(np.full((32,32,3),v,np.uint8))[0] for v in [15,220]]
        result=classify_statistics(stats,self.detector)
        self.assertTrue(result["ambiguous"])
        self.assertEqual(result["label"],"ambiguous")

    def test_reproducible_noise_and_source_unchanged(self):
        source=np.full((32,32,3),120,np.uint8);before=source.copy()
        case={"gain":.35,"power":1,"noise_sigma":3}
        a=synthetic_low_light(source,case,20)
        b=synthetic_low_light(source,case,20)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,synthetic_low_light(source,case,21)))
        np.testing.assert_array_equal(source,before)

    def test_invalid_parameters_have_clear_errors(self):
        with self.assertRaises(ValueError):LuminanceEnhancer("gamma",0)
        with self.assertRaises(ValueError):LuminanceEnhancer("unknown")
        with self.assertRaises(ValueError):LuminanceEnhancer().apply(np.zeros((2,2),np.uint8))
        with self.assertRaises(ValueError):classify_statistics([],self.detector)
        with self.assertRaises(ValueError):illumination_score({"mean":1,"median":1,"p90":1,"dark_pct":99},{"threshold":0})

    def make_video(self,path,values):
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),1,(64,48))
        self.assertTrue(writer.isOpened())
        try:
            for v in values:writer.write(np.full((48,64,3),v,np.uint8))
        finally:writer.release()

    def test_actual_day_night_and_ambiguous_video_paths(self):
        with tempfile.TemporaryDirectory(prefix="a1_test_") as directory:
            root=Path(directory)
            for name,values,label in [("bright",[160]*4,"day"),("dark",[20]*4,"night"),("mixed",[15,220],"ambiguous")]:
                source=root/f"{name}.mp4";dest=root/f"{name}_out.mp4"
                self.make_video(source,values);original_hash=sha256(source)
                result=process_video(source,dest,self.config)
                self.assertEqual(result["decision"]["label"],label)
                self.assertEqual(result["verification"]["decoded_frames"],len(values))
                self.assertEqual(sha256(source),original_hash)
                if label!="night":self.assertEqual(sha256(source),sha256(dest))
                else:
                    cap=cv2.VideoCapture(str(dest));ok,frame=cap.read();cap.release()
                    self.assertTrue(ok);self.assertGreater(float(frame.mean()),25)

    def test_existing_files_and_input_are_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="a1_safety_") as directory:
            root=Path(directory);source=root/"source.mp4";self.make_video(source,[160]*2)
            original_hash=sha256(source)
            with self.assertRaises(FileExistsError):process_video(source,source,self.config)
            target=root/"existing.mp4";target.write_bytes(b"keep this file")
            with self.assertRaises(FileExistsError):process_video(source,target,self.config)
            self.assertEqual(target.read_bytes(),b"keep this file")
            sidecar=root/"new.json";sidecar.write_text("keep this metadata")
            with self.assertRaises(FileExistsError):process_video(source,root/"new.mp4",self.config)
            self.assertEqual(sidecar.read_text(),"keep this metadata")
            self.assertEqual(sha256(source),original_hash)


if __name__=="__main__":unittest.main()
