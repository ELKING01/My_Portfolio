"""Data integrity, numerical checks, model artifacts and API integration tests."""
import io
import json
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from projects.common import ROOT
from projects.premium import train as premium
from projects.credit_risk import train as credit
from projects.credit_risk.encoding import WoEEncoder
from projects.car_damage.data import make_split, preprocess, CLASSES
from projects.car_damage.cnn import CNN, conv_forward, conv_backward, pool, unpool
from projects.medscope.service import psi, validate_record, infer
from projects.medscope.train import load_dataset
from projects.medscope.app import create_app
from portfolio_demo import create_app as create_playground

class DataAndNumericalTests(unittest.TestCase):
    def test_premium_deterministic_and_positive(self):
        a=premium.generate_data(300,1); b=premium.generate_data(300,1)
        pd.testing.assert_frame_equal(a,b)
        self.assertTrue((a.annual_premium>0).all())

    def test_credit_no_outcome_leakage(self):
        frame=credit.generate_data(200,1)
        self.assertIn("post_default_recovery",frame)
        self.assertNotIn("post_default_recovery",credit.FEATURES)
        self.assertNotIn("default",credit.FEATURES)

    def test_woe_transform_only(self):
        frame=credit.generate_data(150,3)
        enc=WoEEncoder().fit(frame[credit.FEATURES],frame.default)
        old=enc.edges_["annual_income"].copy()
        x=frame[credit.FEATURES].copy(); x["annual_income"]*=100
        z=enc.transform(x)
        np.testing.assert_array_equal(old,enc.edges_["annual_income"])
        self.assertEqual(z.shape,(150,7)); self.assertTrue(np.isfinite(z).all())

    def test_car_splits_independent_balanced(self):
        a,y=make_split(5,20); b,v=make_split(5,21)
        self.assertEqual(a.shape,(20,32,32,3))
        self.assertEqual(np.bincount(y).tolist(),[5]*4)
        self.assertTrue(set(im.tobytes() for im in a).isdisjoint(im.tobytes() for im in b))

    def test_convolution_gradient(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(2,5,5,2)); w=rng.normal(size=(3,3,2,3)); b=np.zeros(3)
        out,cache=conv_forward(x,w,b); dout=rng.normal(size=out.shape)
        dx,dw,db=conv_backward(dout,w,cache)
        eps=1e-5
        for array,grad,idx in [(w,dw,(1,2,1,2)),(x,dx,(0,3,2,1)),(b,db,(2,))]:
            initial=array[idx]; array[idx]=initial+eps; hi=(conv_forward(x,w,b)[0]*dout).sum()
            array[idx]=initial-eps; low=(conv_forward(x,w,b)[0]*dout).sum(); array[idx]=initial
            self.assertAlmostEqual((hi-low)/(2*eps),grad[idx],places=5)

    def test_odd_pool_backprop(self):
        x=np.ones((1,5,5,2),np.float32); y=pool(x)
        dx=unpool(np.ones_like(y),x.shape)
        self.assertEqual(y.shape,(1,2,2,2))
        self.assertAlmostEqual(float(dx.sum()),float(y.size))
        self.assertEqual(float(dx[:,4].sum()),0)

    def test_cnn_loss_and_normalization(self):
        images,y=make_split(2,2); x=preprocess(images); cnn=CNN(1)
        p=cnn.predict_proba(x); np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-6)
        loss,g=cnn.loss_grads(x,y)
        self.assertTrue(np.isfinite(loss)); self.assertTrue(all(np.isfinite(v).all() for v in g.values()))
        # Repeated small-batch training must reduce its own loss.
        for _ in range(8):
            _,g=cnn.loss_grads(x,y); cnn.update(g)
        after,_=cnn.loss_grads(x,y); self.assertLess(after,loss)

    def test_psi_identity_and_shift(self):
        self.assertAlmostEqual(psi([20,30,50],[20,30,50]),0)
        self.assertGreater(psi([20,30,50],[90,5,5]),.2)
        self.assertTrue(np.isfinite(psi([0,20],[20,0])))

    def test_medical_class_encoding(self):
        x,y=load_dataset()
        self.assertEqual(x.shape,(569,30)); self.assertEqual(int(y.sum()),212)

class TrainedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=joblib.load(ROOT/"artifacts/medscope/model.joblib")

    def test_reports_valid_and_split_sizes(self):
        for project,total in [("premium",6000),("credit_risk",8000),("car_damage",1220),("medscope",569)]:
            report=json.loads((ROOT/"reports"/project/"metrics.json").read_text())
            self.assertEqual(sum(report["split"][k] for k in ["train","validation","test"]),total)

    def test_premium_example(self):
        record=dict(age=39,bmi=26,dependents=2,chronic_conditions=0,prior_claims=1,plan="standard",region="east")
        self.assertGreater(premium.predict(record),0)
        record["bmi"]=None
        self.assertGreater(premium.predict(record),0)
        record["age"]=9
        with self.assertRaises(ValueError): premium.predict(record)

    def test_credit_example(self):
        record=dict(annual_income=60000,loan_amount=14000,debt_to_income=.28,credit_history_years=8,
                    delinquencies=1,utilization=.4,installment_to_income=.105)
        self.assertTrue(0<=credit.predict(record)<=1)
        record["post_default_recovery"]=.1
        with self.assertRaises(ValueError): credit.predict(record)

    def test_car_checkpoint(self):
        model=CNN.load(ROOT/"artifacts/car_damage/cnn.npz")
        x,_=make_split(1,99)
        np.testing.assert_allclose(model.predict_proba(preprocess(x)).sum(axis=1),1,atol=1e-6)

    def test_medical_bad_inputs(self):
        ref=self.bundle["examples"][0]["features"].copy()
        ref["mean radius"]=float("nan")
        with self.assertRaises(ValueError): validate_record(ref,self.bundle["features"])
        ref.pop("mean radius")
        with self.assertRaises(ValueError): validate_record(ref,self.bundle["features"])

    def test_medical_inference_explanation(self):
        ref=self.bundle["examples"][0]["features"].copy()
        prediction=infer(self.bundle,ref)
        self.assertTrue(0<=prediction["score"]<=1)
        self.assertEqual(len(prediction["sensitivity"]),6)
        ref["mean radius"]=1000
        self.assertTrue(infer(self.bundle,ref)["review_flag"])

class APITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.client=TestClient(create_app(db_path=Path(self.temp.name)/"test.sqlite3"))

    def tearDown(self):
        self.client.close(); self.temp.cleanup()

    def test_health_and_ui(self):
        self.assertEqual(self.client.get("/api/health").json()["status"],"ok")
        self.assertIn("MedScope",self.client.get("/").text)
        self.assertEqual(self.client.get("/assets/app.js").status_code,200)
        self.assertEqual(self.client.get("/api/report").status_code,200)

    def test_inference_logged_and_history_redacted(self):
        data=self.client.get("/api/meta").json()
        record=data["examples"][0]["features"]
        res=self.client.post("/api/predict",json={"features":record})
        self.assertEqual(res.status_code,200)
        history=self.client.get("/api/history").json()
        self.assertEqual(len(history),1)
        self.assertNotIn("features",history[0])
        self.assertEqual(self.client.get("/api/monitor").json()["features"],[])

    def test_validation(self):
        self.assertEqual(self.client.post("/api/predict",json={"features":{"x":2}}).status_code,422)
        self.assertEqual(self.client.get("/api/history").json(),[])
        self.assertEqual(self.client.post("/api/demo-batch",json={"scenario":"invalid"}).status_code,422)

    def test_monitor_batch_shift_and_clear(self):
        baseline=self.client.post("/api/demo-batch",json={"scenario":"reference"}).json()
        self.assertEqual(baseline["sample_count"],40)
        self.assertEqual(len(baseline["features"]),30)
        changed=self.client.post("/api/demo-batch",json={"scenario":"shifted"}).json()
        self.assertEqual(changed["sample_count"],80)
        self.assertGreater(changed["shifted_features"],0)
        self.assertEqual(changed["sources"],{"reference":40,"shifted":40})
        self.assertTrue(self.client.delete("/api/history").json()["cleared"])
        self.assertEqual(self.client.get("/api/monitor").json()["sample_count"],0)

    def test_playground_inference(self):
        with TestClient(create_playground()) as client:
            self.assertIn("ML Lab",client.get("/").text)
            self.assertIn("car_damage",client.get("/api/results").json())
            premium=client.post("/api/premium",json={"features":dict(age=39,bmi=26,dependents=2,
                       chronic_conditions=0,prior_claims=1,plan="standard",region="east")})
            self.assertEqual(premium.status_code,200)
            credit=client.post("/api/credit",json={"features":dict(annual_income=60000,loan_amount=14000,
                debt_to_income=.28,credit_history_years=8,delinquencies=1,utilization=.4,installment_to_income=.105)})
            self.assertEqual(credit.status_code,200)
            sample=client.get("/api/car/sample").content
            result=client.post("/api/car",files={"image":("sample.png",io.BytesIO(sample),"image/png")})
            self.assertEqual(result.status_code,200)
            self.assertIn(result.json()["class"],CLASSES)
            self.assertAlmostEqual(sum(result.json()["scores"].values()),1,places=5)
            self.assertEqual(client.post("/api/car",files={"image":("invalid.png",b"bad","image/png")}).status_code,422)

if __name__=="__main__": unittest.main()
