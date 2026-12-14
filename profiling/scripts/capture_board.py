"""From Platform/: python3 ../profiling/scripts/capture_board.py RESULT_DIR plain|trace
Uses the project boot protocol. Reprograms volatile FPGA configuration only.
"""
from pathlib import Path
import sys, subprocess, time, re, json, serial, hashlib, os
sys.path.insert(0,str(Path('sw').resolve()))
import upload
dest=Path(sys.argv[1]).resolve()
mode=sys.argv[2]
assert mode in ['plain','trace']
dest.mkdir(exist_ok=True,parents=True)
bit=Path('build/out.bit').resolve()
fw=Path('build/board_'+mode+'/main.bin').resolve()
assert bit.exists() and fw.exists()
ports=list(Path('/dev/serial/by-id').glob('*Digilent*if01-port0'))
assert len(ports)==1,ports
ref=[l.split()[1:4] for l in Path('tools/profiles/24_80mhz.trace').read_text().splitlines() if l.startswith('@N ')]
assert len(ref)==1790
def log(*a):print(time.strftime('%T'),*a,flush=True)
def read_until(token,seconds,f):
    data=bytearray()
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        chunk=uart.read(max(1,uart.in_waiting))
        if chunk:
            f.write(chunk);f.flush();data.extend(chunk)
            if token in data:return bytes(data)
    raise TimeoutError((token,data[-280:]))
def run_tcl(script,name,args=()):
    with open(dest/(mode+'_'+name+'.log'),'wb') as f:
        cmd=['vivado','-mode','batch','-nojournal','-nolog','-notrace','-source',str(script)]
        if args:cmd+=['-tclargs',*map(str,args)]
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1500)
def transfer():
    script,_=upload.create_jtag_tcl(str(fw))
    try:
        # Same project AXI transactions, with progress written to a file instead of a TCP server.
        setup=Path('hw/jtag_server.tcl').read_text().split('proc read_and_execute')[0]
        local=dest/(mode+'_write.tcl')
        local.write_text(setup+'\nset ::client_sock [open {'+str(dest/(mode+'.progress'))+'} w]\nsource {'+script+'}\nclose $::client_sock\nclose_hw_target\ndisconnect_hw_server\nclose_hw_manager\nputs TRANSFER_OK\n')
        run_tcl(local,'upload')
        assert 'TRANSFER_OK' in (dest/(mode+'_upload.log')).read_text(errors='replace')
    finally:Path(script).unlink(missing_ok=True)
results=[]
with serial.Serial(str(ports[0]),115200,timeout=.1,exclusive=True) as uart,open(dest/(mode+'_boot.uart'),'wb') as boot:
    log(mode,'waiting for SYNC')
    try:read_until(b'SYNC',2,boot)
    except TimeoutError:
        log('Reprogramming same bitstream for bootloader SYNC')
        run_tcl('hw/program.tcl','program',[bit])
        read_until(b'SYNC',15,boot)
    log('SYNC received, uploading',fw.stat().st_size)
    transfer()
    uart.write(upload.BOOT_DONE)
    menu=read_until(b'main>',30,boot)
    assert b't: TFLM' in menu,menu[-400:]
    uart.write(b'i')
    info=read_until(b'main>',10,boot)
    assert b'80000000 Hz' in info and b'bert_medium_int8' in info,info
    log('board menu and firmware clock confirmed')
    for i in range(1,4):
        stem=mode+str(i)
        with open(dest/(stem+'.uart'),'xb') as f:
            uart.write(b't')
            data=read_until(b'main>',100,f).decode(errors='replace').replace('\r','')
        cycles=list(map(int,re.findall(r'Cycles:\s*(\d+)',data)))
        assert len(cycles)==6 and sum(cycles[:5])==cycles[-1],cycles
        assert data.count('ALL OUTPUTS PASS')==5 and 'Total FAIL: 0' in data,data[-500:]
        lines=[l for l in data.splitlines() if l.startswith('@N ')]
        if mode=='trace':
            assert [l.split()[1:4] for l in lines]==ref,len(lines)
            assert all(len(l.split())==7 and l.split()[4].isdigit() for l in lines)
            (dest/(stem+'.trace')).write_text('\n'.join(lines)+'\n')
        else:assert not lines
        results.append(cycles[:5])
        log(stem,'5 PASS',cycles,'nodes',len(lines))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
(dest/(mode+'.json')).write_text(json.dumps(dict(mode=mode,clock=80000000,cycles=results,bit=sha(bit),fw=sha(fw),passed=15),indent=2))
