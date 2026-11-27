from analysis import *
rows=[]
for file in sorted(data.glob('*.wav')):
    fs,v=wavfile.read(file)
    v=v.astype(float)
    if v.ndim==2:v=v.mean(1)
    f,p=signal.welch(v,fs,nperseg=min(4096,len(v)))
    rows.append([file.stem.split('_')[-1],fs,len(v)/fs,f[p.argmax()]])
pd.DataFrame(rows,columns=['example','sample_rate_Hz','clip_seconds','whole_clip_Welch_peak_Hz']).to_csv('audio_examples.csv',index=False)
