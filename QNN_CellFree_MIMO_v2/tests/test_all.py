"""
tests/test_all.py - Unit Tests
================================
Run from project root:
    Windows:   python -m pytest tests\ -v
    Mac/Linux: python -m pytest tests/ -v
"""
import sys, os
# Add src/ to path (Windows safe)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC  = os.path.join(_ROOT, 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pytest
from config        import N_AP, N_user, N_Tx, N_qubit_cloud, N_qubit_edge
from channel_model import generate_channel, add_csi_noise, make_dataset
from rates         import rate_mk, rate_user_k, sum_rate, mr_precoding, ideal_capacity

class TestChannel:
    def test_shape(self):
        H = generate_channel(); assert H.shape == (N_AP, N_user, N_Tx)
    def test_complex(self):
        H = generate_channel(); assert H.dtype == complex
    def test_csi_shape(self):
        H = generate_channel(); assert add_csi_noise(H).shape == H.shape
    def test_dataset(self):
        ds = make_dataset(5); assert len(ds) == 5

class TestRates:
    def setup_method(self):
        np.random.seed(0)
        self.H   = generate_channel()
        self.V   = mr_precoding(self.H)
        self.gam = np.zeros((N_AP,N_user),dtype=int)
        self.gam[0,0]=self.gam[1,1]=self.gam[2,2]=self.gam[3,0]=1
    def test_rate_mk(self):     assert rate_mk(self.H,0,0,self.V) >= 0
    def test_rate_user(self):   assert rate_user_k(self.H,0,self.V,self.gam) >= 0
    def test_sum_rate(self):    assert sum_rate(self.H,self.V,self.gam) > 0
    def test_mr_norm(self):
        for m in range(N_AP): assert abs(np.linalg.norm(self.V[m])-1) < 1e-6
    def test_ideal_cap(self):   assert ideal_capacity(self.H,0) <= 0

class TestCloudQNN:
    def setup_method(self):
        from cloud_qnn import CloudQNN
        np.random.seed(0); self.cloud=CloudQNN(seed=0); self.H=generate_channel()
    def test_qubit_count(self):   assert self.cloud.nq == N_qubit_cloud
    def test_forward_shape(self): assert self.cloud.forward(self.H).shape == (N_AP,)
    def test_forward_range(self):
        o = self.cloud.forward(self.H); assert np.all(np.abs(o) <= 1+1e-6)
    def test_decode_shape(self):
        assert self.cloud.decode(self.cloud.forward(self.H)).shape == (N_AP,N_user)
    def test_all_users_served(self):
        gam = self.cloud.decode(self.cloud.forward(self.H))
        for k in range(N_user): assert gam[:,k].sum() >= 1
    def test_loss_positive(self):
        gam = self.cloud.decode(self.cloud.forward(self.H))
        assert self.cloud.compute_loss(self.H, gam) >= 0
    def test_circuit_builds(self):
        qc = self.cloud.build_circuit(self.H); assert qc.num_qubits == self.cloud.nq

class TestEdgeQNN:
    def setup_method(self):
        from edge_qnn import EdgeQNN
        np.random.seed(0); self.edge=EdgeQNN(m=0,seed=0); self.H=generate_channel()
        self.gam=np.zeros((N_AP,N_user),dtype=int); self.gam[0,0]=1
    def test_qubit_count(self):  assert self.edge.n == N_qubit_edge
    def test_forward_shape(self):
        assert self.edge.forward(self.H[0],self.gam[0]).shape == (N_user,)
    def test_forward_range(self):
        m = self.edge.forward(self.H[0],self.gam[0]); assert np.all(np.abs(m)<=1+1e-6)
    def test_decode_norm(self):
        m = self.edge.forward(self.H[0],self.gam[0])
        assert abs(np.linalg.norm(self.edge.decode_precoding(m))-1) < 1e-6
    def test_infer_norm(self):
        assert abs(np.linalg.norm(self.edge.infer(self.H[0],self.gam[0]))-1) < 1e-6

class TestBaseline:
    def test_shapes(self):
        from baseline import search_based_assignment
        H=generate_channel(); gam,V=search_based_assignment(H)
        assert gam.shape==(N_AP,N_user) and V.shape==(N_AP,N_Tx)
    def test_norms(self):
        from baseline import search_based_assignment
        H=generate_channel(); _,V=search_based_assignment(H)
        for m in range(N_AP): assert abs(np.linalg.norm(V[m])-1)<1e-6
