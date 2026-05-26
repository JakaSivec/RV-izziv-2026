potek pogona programa
Z ukazom "cd /media/FastDataMama/jakas/projekt2" se pomaknite v mapov kateri se nahaja projekt2

Z ukazom "docker build -t hand10 ."
zbuildate docker image

Z ukazom "docker run --shm-size=16g -it   -v $(pwd):/workspace   -v /media/FastDataMama/data_rv_26:/data   -w /workspace   hand10 bash"
zbuildate workspace v katerem lahko nato poženete python datoteke

naprimer "python3 main.py /data/Data/patient_022/patient_022camP_0_20230907_14_06_19.mp4" kjer je prvi argument ime programa drugi pa lokacija in ime videa ki ga hočemo obdelati.
                    