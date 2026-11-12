"""Populate sklearn's cache from the supplied gz so fetch_kddcup99 works offline.
Uses exactly the parsing that sklearn's _fetch_brute_kddcup99 uses."""
import os, joblib, numpy as np
from gzip import GzipFile
from sklearn.datasets import get_data_home
import sklearn.datasets._kddcup99 as m
src = "/mnt/user-data/uploads/kddcup_data_10_percent.gz"
d = os.path.join(get_data_home(), "kddcup99_10-py3"); os.makedirs(d, exist_ok=True)
dt = [("duration",int),("protocol_type","S4"),("service","S11"),("flag","S6"),("src_bytes",int),("dst_bytes",int),("land",int),("wrong_fragment",int),("urgent",int),("hot",int),("num_failed_logins",int),("logged_in",int),("num_compromised",int),("root_shell",int),("su_attempted",int),("num_root",int),("num_file_creations",int),("num_shells",int),("num_access_files",int),("num_outbound_cmds",int),("is_host_login",int),("is_guest_login",int),("count",int),("srv_count",int),("serror_rate",float),("srv_serror_rate",float),("rerror_rate",float),("srv_rerror_rate",float),("same_srv_rate",float),("diff_srv_rate",float),("srv_diff_host_rate",float),("dst_host_count",int),("dst_host_srv_count",int),("dst_host_same_srv_rate",float),("dst_host_diff_srv_rate",float),("dst_host_same_src_port_rate",float),("dst_host_srv_diff_host_rate",float),("dst_host_serror_rate",float),("dst_host_srv_serror_rate",float),("dst_host_rerror_rate",float),("dst_host_srv_rerror_rate",float),("labels","S16")]
DT = np.dtype(dt)
Xy=[]
with GzipFile(src,"r") as f:
    for line in f.readlines(): Xy.append(line.decode().replace("\n","").split(","))
Xy=np.asarray(Xy,dtype=object)
for j in range(42): Xy[:,j]=Xy[:,j].astype(DT[j])
joblib.dump(Xy[:,:-1],os.path.join(d,"samples"),compress=3)
joblib.dump(Xy[:,-1],os.path.join(d,"targets"),compress=3)
print("cached at",d)
