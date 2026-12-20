from sources import *
def read(f):
    p=start(f)
    ids=load('id');q=P/"id.txt"
    ids.to_csv(q,index=False,header=False)
    dest=P/(f+'.part');h=hashlib.sha256()
    with p.open('rb') as inp,dest.open('wb') as out:
        command=subprocess.Popen([str(P/'vparse'),str(q),'1' if f=='vitalPeriodic' else '0'],stdin=subprocess.PIPE,stdout=out)
        try:
            while (chunk:=inp.read(1024*1024)):
                h.update(chunk);command.stdin.write(chunk)
        finally:
            command.stdin.close()
            ret=command.wait()
            print(f,'exit',ret,flush=True)
            assert ret==0
        assert h.hexdigest()==X[p.name]
    dest.replace(P/(f+'.bin'))
    print(f,'hash pass',flush=True)
if __name__=='__main__':
    for f in ('vitalAperiodic','vitalPeriodic'):read(f)
