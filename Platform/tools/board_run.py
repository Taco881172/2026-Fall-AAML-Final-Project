#!/usr/bin/env python3
"""Program the board and run the menu's test without a keyboard.

  tools/board_run.py <tree>/Platform <log> [--prog] [--keys t] [--timeout 900]

--prog  program <tree>/Platform/build/out.bit first (hw/program.tcl). Use it
        for every run: uploading over a firmware that is still running leaves
        the CPU and its caches in the old state (AllocateTensors then fails).
Then uploads <tree>/Platform/build/sw/main.bin with sw/upload.py inside a
pseudo-terminal, sends the keys when the menu prompt shows, and stops once
the summary of the test has been printed (or the menu comes back without one).
Unlike `make prog` / `make run` it does not `killall vivado`: only the JTAG
helper processes (hw_server and the upload server) are stopped, so a Vivado
build running in another tree survives. Bitstream and firmware must already
be built. Prints the PASS / Cycles / Time lines; the whole UART output is in
<log>.
"""
import os, pty, re, select, subprocess, sys, time

VIVADO = "/tools/Xilinx/Vivado/2024.1/bin/vivado"


def stop_jtag_helpers():
    for pat in ("vivado_jtag_server.tcl", "hw/jtag_server.tcl", "program.tcl"):
        subprocess.run(["pkill", "-f", pat], stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-x", "hw_server"], stderr=subprocess.DEVNULL)
    time.sleep(2)


def main():
    args = sys.argv[1:]
    plat, log = os.path.abspath(args[0]), os.path.abspath(args[1])
    prog = "--prog" in args
    keys = args[args.index("--keys") + 1] if "--keys" in args else "t"
    timeout = int(args[args.index("--timeout") + 1]) if "--timeout" in args else 900
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(VIVADO) + ":" + env["PATH"]

    stop_jtag_helpers()
    if prog:
        bit = os.path.join(plat, "build", "out.bit")
        r = subprocess.run(
            [VIVADO, "-mode", "batch", "-source", os.path.join(plat, "hw", "program.tcl"),
             "-notrace", "-nolog", "-nojournal", "-tclargs", bit],
            cwd=os.path.dirname(log), env=env, capture_output=True, text=True, timeout=300)
        tail = "\n".join(r.stdout.splitlines()[-6:])
        print("program rc=%d\n%s" % (r.returncode, tail))
        if r.returncode != 0 or "ERROR" in r.stdout:
            print(r.stdout[-2000:])
            sys.exit(2)
        stop_jtag_helpers()   # program.tcl leaves hw_server; upload.py starts its own

    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(plat)
        os.execve(sys.executable, [sys.executable, "sw/upload.py", "build/sw/main.bin"], env)
    out = b""
    sent = False
    done_at = None
    start = time.time()
    status = 1
    with open(log, "wb") as f:
        while True:
            if time.time() - start > timeout:
                print("TIMEOUT after %d s" % timeout)
                status = 3
                break
            r, _, _ = select.select([fd], [], [], 0.5)
            if r:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                out += data
                f.write(data)
                f.flush()
            text = out.decode("utf-8", "replace")
            if not sent and "main>" in text:
                time.sleep(0.5)
                os.write(fd, keys.encode())
                sent = True
                mark = len(out)
            if sent and done_at is None:
                tail = out[mark:].decode("utf-8", "replace")
                if "Total for" in tail and re.search(r"Total for[\s\S]*Time[^\n]*\n[\s\S]*main>", tail):
                    done_at = time.time()
                    status = 0
                elif "main>" in tail:        # back at the menu without a summary
                    done_at = time.time()
                    status = 5
            if done_at is not None and time.time() - done_at > 1.0:
                break
            if "[ERROR]" in text[-400:]:
                status = 4
                time.sleep(1)
                break
    try:
        os.write(fd, b"\x03")   # upload.py's own quit key (no SIGINT: that one does killall)
    except OSError:
        pass
    time.sleep(1)
    try:
        os.kill(pid, 15)
    except OSError:
        pass
    try:
        os.waitpid(pid, 0)
    except OSError:
        pass
    stop_jtag_helpers()
    text = out.decode("utf-8", "replace").replace("\r", "")
    for line in text.splitlines():
        if re.search(r"Status\]|^Cycles:|^Time \(|Total PASS|Total FAIL|ERROR|[Ff]ailed|Unsupported", line):
            print(line)
    sys.exit(status)


if __name__ == "__main__":
    main()
