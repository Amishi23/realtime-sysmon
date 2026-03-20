"""
Metrics Collector
Wraps psutil to collect CPU, memory, disk, network, and process data.
"""
import time
import psutil


class MetricsCollector:
    def __init__(self):
        # Warm up psutil CPU measurement (first call is always 0.0)
        psutil.cpu_percent(interval=None)
        self._prev_net = psutil.net_io_counters()
        self._prev_time = time.time()

    def collect(self) -> dict:
        now = time.time()
        elapsed = now - self._prev_time

        # ── CPU ──────────────────────────────────────────────────────────────
        cpu_percent = psutil.cpu_percent(interval=None)
        cpu_per_core = psutil.cpu_percent(percpu=True)
        cpu_freq = psutil.cpu_freq()
        load_avg = psutil.getloadavg()  # 1, 5, 15-min averages

        # ── Memory ───────────────────────────────────────────────────────────
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()

        # ── Disk ─────────────────────────────────────────────────────────────
        disk = psutil.disk_usage("/")
        disk_io = psutil.disk_io_counters()

        # ── Network (bytes/sec since last sample) ─────────────────────────────
        curr_net = psutil.net_io_counters()
        net_sent_rate = (curr_net.bytes_sent - self._prev_net.bytes_sent) / elapsed
        net_recv_rate = (curr_net.bytes_recv - self._prev_net.bytes_recv) / elapsed
        self._prev_net = curr_net
        self._prev_time = now

        # ── Top processes (by CPU) ────────────────────────────────────────────
        top_procs = []
        for proc in sorted(
            psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]),
            key=lambda p: p.info["cpu_percent"] or 0,
            reverse=True,
        )[:5]:
            top_procs.append({
                "pid": proc.info["pid"],
                "name": proc.info["name"],
                "cpu": round(proc.info["cpu_percent"] or 0, 1),
                "mem": round(proc.info["memory_percent"] or 0, 1),
            })

        return {
            "timestamp": now,
            "cpu": {
                "percent": cpu_percent,
                "per_core": cpu_per_core,
                "freq_mhz": round(cpu_freq.current, 1) if cpu_freq else None,
                "load_avg_1m": round(load_avg[0], 2),
                "load_avg_5m": round(load_avg[1], 2),
                "load_avg_15m": round(load_avg[2], 2),
            },
            "memory": {
                "percent": vm.percent,
                "used_gb": round(vm.used / 1e9, 2),
                "total_gb": round(vm.total / 1e9, 2),
                "available_gb": round(vm.available / 1e9, 2),
                "swap_percent": swap.percent,
            },
            "disk": {
                "percent": disk.percent,
                "used_gb": round(disk.used / 1e9, 2),
                "total_gb": round(disk.total / 1e9, 2),
                "read_mb": round((disk_io.read_bytes if disk_io else 0) / 1e6, 1),
                "write_mb": round((disk_io.write_bytes if disk_io else 0) / 1e6, 1),
            },
            "network": {
                "sent_kbps": round(net_sent_rate / 1024, 1),
                "recv_kbps": round(net_recv_rate / 1024, 1),
                "total_sent_mb": round(curr_net.bytes_sent / 1e6, 1),
                "total_recv_mb": round(curr_net.bytes_recv / 1e6, 1),
            },
            "processes": top_procs,
        }
