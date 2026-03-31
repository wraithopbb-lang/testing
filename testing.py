import os
import yaml
import asyncio
import httpx
import psutil
import platform
import re
import socket
import glob
from typing import Optional, Dict, Any, List
from pathlib import Path
from dataclasses import dataclass, asdict

# Optional: pynvml for NVIDIA on Linux (best accuracy)
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False


@dataclass
class GPUInfo:
    """Structured GPU information"""
    name: str
    vram_gb: int
    device_id: str          # Docker device index or platform-specific ID
    vendor: str             # "nvidia", "amd", "intel", "apple"
    memory_type: str = "dedicated"  # "dedicated" or "unified"
    pci_id: Optional[str] = None    # Optional: PCI bus ID for advanced use
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict"""
        return asdict(self)


class OrtcloudAutoConfigure:
    """
    Auto-configure Ortcloud node:
    1. Detect hardware (CPU/RAM/Disk/GPU/IP)
    2. Register with main server
    3. Setup Docker + run commands + configure Nginx
    4. Confirm setup → receive API key
    5. Persist config to configure.yaml
    """
    
    def __init__(
        self, 
        config_path: str = "configure.yaml", 
        server_url: str = "https://main.ortcloud.space/api"
    ):
        self.config_path = Path(config_path)
        self.server_url = server_url.rstrip('/')
        self.system = platform.system()

    async def ensure_configured(self) -> bool:
        """
        Main entry point.
        Returns True if config exists or was successfully created.
        """
        if self.config_path.exists():
            print(f"✅ Configuration found at {self.config_path}")
            return True
        
        print(f"⚠️ Configuration missing. Starting auto-configuration on {self.system}...")
        return await self._perform_configuration()

    async def _perform_configuration(self) -> bool:
        """Full configuration workflow"""
        try:
            # Step 1: Detect all hardware
            hardware_info = await self._gather_hardware_specs()
            if not hardware_info:
                print("❌ Failed to detect hardware specifications.")
                return False

            print(f"📊 Detected Hardware:")
            for key, value in hardware_info.items():
                if key not in ['gpus']:  # Skip verbose GPU list
                    print(f"   • {key}: {value}")
            if hardware_info.get('gpus'):
                for gpu in hardware_info['gpus']:
                    print(f"   • GPU: {gpu['name']} | {gpu['vram_gb']}GB {gpu['memory_type']}")

            async with httpx.AsyncClient(timeout=120.0) as client:
                # Step 2: Register with main server
                print(f"📡 Registering with {self.server_url}/register ...")
                setup_response = await client.post(
                    f"{self.server_url}/register",
                    json=hardware_info
                )

                if setup_response.status_code != 200:
                    print(f"❌ Server rejected registration: {setup_response.status_code}")
                    print(f"   Response: {setup_response.text[:200]}")
                    return False

                setup_data = setup_response.json()
                dockerfile = setup_data.get("dockerfile")
                commands = setup_data.get("setup_commands", [])
                domain = setup_data.get("domain")

                if not all([dockerfile, domain]):
                    print("❌ Server did not return required setup data (dockerfile/domain).")
                    return False

                # Step 3: Platform-specific setup
                if self.system == "Darwin":
                    # macOS: Native execution recommended for GPU
                    print("🍎 macOS detected: Preparing for native execution")
                    await self._setup_native_macos()
                else:
                    # Linux/Windows: Docker setup with GPU flags
                    if not await self._setup_docker(dockerfile, hardware_info.get("docker_gpu_flag", "")):
                        return False

                # Step 4: Run setup commands concurrently
                if commands and not await self._run_setup_commands(commands):
                    print("⚠️ Some setup commands failed, continuing...")

                # Step 5: Configure Nginx with domain
                if not await self._configure_nginx(domain):
                    print("⚠️ Nginx configuration failed, continuing...")

                # Step 6: Confirm setup to server
                print(f"✅ Setup complete. Confirming with server...")
                confirm_response = await client.post(
                    f"{self.server_url}/confirm-setup",
                    json={
                        "ip": hardware_info["ip"],
                        "domain": domain,
                        "status": "ready",
                        "system": self.system
                    }
                )

                if confirm_response.status_code != 200:
                    print("❌ Server failed to validate setup.")
                    return False

                confirm_data = confirm_response.json()
                api_key = confirm_data.get("serverapi_key")

                if not api_key:
                    print("❌ Server did not return API key.")
                    return False

                # Step 7: Save final configuration
                final_config = {
                    **hardware_info,
                    "domain": domain,
                    "serverapi_key": api_key,
                    "status": "active",
                    "configured_at": asyncio.get_event_loop().time()
                }
                self._save_config_file(final_config)
                
                print(f"\n🎉 Auto-configuration completed successfully!")
                print(f"   • Domain: {domain}")
                print(f"   • API Key: {api_key[:10]}...")
                print(f"   • Config saved: {self.config_path}")
                return True

        except httpx.RequestError as e:
            print(f"❌ Network error: {e}")
            return False
        except Exception as e:
            print(f"❌ Unexpected error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ==================== HARDWARE DETECTION ====================
    
    async def _gather_hardware_specs(self) -> Optional[Dict[str, Any]]:
        """Gather all hardware specs including detailed GPU info"""
        try:
            # IP Address (public preferred)
            public_ip = await self._get_public_ip()
            local_ip = await self._get_local_ip()
            ip = public_ip if public_ip != "unknown" else local_ip

            # System resources
            ram_gb = psutil.virtual_memory().total // (1024 ** 3)
            cpu_cores = psutil.cpu_count(logical=True)
            disk_gb = psutil.disk_usage('/').total // (1024 ** 3)
            
            # Location & provider
            location = await self._detect_location()
            provider = await self._detect_provider()
            
            # GPU detection (multi-GPU, cross-platform)
            gpus = await self._detect_gpus()
            
            # Build specs dict
            specs = {
                "ip": ip,
                "ram": ram_gb,
                "cpu": cpu_cores,
                "disk": disk_gb,
                "location": location,
                "provider": provider,
                "system": self.system,
                "gpu_count": len(gpus),
            }
            
            # Add GPU details if any
            if gpus:
                specs["gpus"] = [gpu.to_dict() for gpu in gpus]
                specs["total_gpu_vram"] = sum(g.vram_gb for g in gpus)
                specs["docker_gpu_flag"] = self._generate_docker_gpu_flag(gpus, self.system)
                # Backward compatibility: send primary GPU VRAM
                specs["gpu"] = gpus[0].vram_gb
            else:
                specs["docker_gpu_flag"] = ""
                specs["gpu"] = None
            
            return specs
            
        except Exception as e:
            print(f"❌ Hardware detection failed: {e}")
            return None

    async def _get_public_ip(self) -> str:
        """Get public IP via external APIs with fallbacks"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                services = [
                    "https://api.ipify.org?format=text",
                    "https://ifconfig.me/ip",
                    "https://icanhazip.com"
                ]
                for service in services:
                    try:
                        response = await client.get(service)
                        if response.status_code == 200:
                            ip = response.text.strip()
                            # Basic IP validation
                            if re.match(r'^\d{1,3}(?:\.\d{1,3}){3}$', ip):
                                return ip
                    except Exception:
                        continue
                return "unknown"
        except Exception:
            return "unknown"

    async def _get_local_ip(self) -> str:
        """Get local interface IP as fallback"""
        try:
            if self.system == "Windows":
                process = await asyncio.create_subprocess_shell(
                    "ipconfig | findstr 'IPv4' | findstr /v '169.254' | head -1",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    shell=True
                )
            else:
                process = await asyncio.create_subprocess_shell(
                    "ip addr show | grep 'inet ' | grep -v '127.0.0.1' | grep -v '169.254' | awk '{print $2}' | cut -d/ -f1 | head -n1",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
            stdout, _ = await process.communicate()
            ip = stdout.decode().strip()
            return ip if ip else "unknown"
        except Exception:
            return "unknown"

    async def _detect_location(self) -> str:
        """Detect server location via IP geolocation"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get("https://ipapi.co/json/")
                if response.status_code == 200:
                    data = response.json()
                    return data.get("country", "unknown").lower()
        except Exception:
            pass
        return "unknown"

    async def _detect_provider(self) -> str:
        """Detect hosting provider from org string"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get("https://ipapi.co/json/")
                if response.status_code == 200:
                    data = response.json()
                    org = data.get("org", "").lower()
                    providers = {
                        "hostinger": "hostinger",
                        "aws": "aws", "amazon": "aws",
                        "digitalocean": "digitalocean",
                        "google": "gcp", "gcp": "gcp",
                        "azure": "azure", "microsoft": "azure",
                        "ovh": "ovh", "hetzner": "hetzner",
                        "vultr": "vultr", "linode": "linode"
                    }
                    for key, provider in providers.items():
                        if key in org:
                            return provider
        except Exception:
            pass
        return "unknown"

    # ==================== GPU DETECTION (Cross-Platform, Multi-GPU) ====================
    
    async def _detect_gpus(self) -> List[GPUInfo]:
        """Detect ALL GPUs with name, VRAM, device_id, vendor"""
        gpus: List[GPUInfo] = []
        
        try:
            if self.system == "Darwin":
                gpus = await self._detect_gpus_macos()
            elif self.system == "Linux":
                gpus = await self._detect_gpus_linux()
            elif self.system == "Windows":
                gpus = await self._detect_gpus_windows()
        except Exception as e:
            print(f"⚠️ GPU detection failed on {self.system}: {e}")
        
        # Log results
        if gpus:
            for i, gpu in enumerate(gpus):
                print(f"🎮 GPU #{i+1}: {gpu.name} | {gpu.vram_gb}GB {gpu.memory_type} | ID: {gpu.device_id}")
        else:
            print("🔍 No dedicated GPU detected (CPU-only mode)")
        
        return gpus

    async def _detect_gpus_macos(self) -> List[GPUInfo]:
        """Detect GPUs on macOS - Multiple detection methods"""
        gpus: List[GPUInfo] = []
        
        # Method 1: Check for Apple Silicon via architecture (MOST RELIABLE)
        try:
            process = await asyncio.create_subprocess_shell(
                "uname -m",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await process.communicate()
            arch = stdout.decode().strip()
            
            if arch == "arm64":  # Apple Silicon
                # Get exact chip model via sysctl
                try:
                    process2 = await asyncio.create_subprocess_shell(
                        "sysctl -n machdep.cpu.brand_string",
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE
                    )
                    stdout2, _ = await process2.communicate()
                    cpu_string = stdout2.decode().strip()
                    
                    # Extract chip model from CPU string
                    # Examples: "Apple M3 Pro", "Apple M2 Max", "Apple M1"
                    chip_match = re.search(r'Apple\s+(M[1-4](?:\s+(?:Pro|Max|Ultra))?)', cpu_string, re.IGNORECASE)
                    if chip_match:
                        chip_name = chip_match.group(1).strip()
                    else:
                        # Fallback: just use "Apple Silicon"
                        chip_name = "Apple Silicon"
                    
                except Exception:
                    chip_name = "Apple Silicon"
                
                # Get unified memory
                total_ram = psutil.virtual_memory().total // (1024 ** 3)
                
                gpus.append(GPUInfo(
                    name=chip_name,
                    vram_gb=total_ram,  # Unified memory = GPU accessible
                    device_id="apple-silicon-0",
                    vendor="apple",
                    memory_type="unified"
                ))
                print(f" {chip_name} detected: {total_ram}GB unified memory (ARM64)")
                return gpus
        except Exception as e:
            print(f"⚠️ Apple Silicon detection via uname failed: {e}")
        
        # Method 2: system_profiler SPDisplaysDataType (fallback)
        try:
            process = await asyncio.create_subprocess_shell(
                "system_profiler SPDisplaysDataType",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                print(f"⚠️ system_profiler failed: {stderr.decode()[:200]}")
                return gpus
            
            output = stdout.decode()
            
            # Debug: Print first 500 chars if no GPU found
            if not output.strip():
                print("⚠️ system_profiler returned empty output")
                return gpus
            
            # Look for Apple Silicon indicators in display output
            apple_patterns = [
                r'Apple\s+(M[1-4](?:\s+(?:Pro|Max|Ultra))?)',
                r'Chipset Model:\s*Apple\s+(M[1-4][^\n]+)',
                r'AMD\s+(Radeon\s+[^\n]+)',
                r'Intel\s+(Iris|[^\n]+)',
            ]
            
            for pattern in apple_patterns:
                match = re.search(pattern, output, re.IGNORECASE)
                if match:
                    name = match.group(0).strip()
                    
                    # Extract VRAM
                    vram = None
                    for vram_pattern in [r'VRAM\s*\(?:Total\)?:\s*([\d.]+)\s*GB', r'Memory:\s*([\d.]+)\s*GB']:
                        vram_match = re.search(vram_pattern, output, re.IGNORECASE)
                        if vram_match:
                            vram = int(float(vram_match.group(1)))
                            break
                    
                    # For Apple Silicon, use unified memory
                    if "Apple M" in name or arch == "arm64":
                        total_ram = psutil.virtual_memory().total // (1024 ** 3)
                        vram = total_ram
                        vendor = "apple"
                        memory_type = "unified"
                    else:
                        vendor = "amd" if "AMD" in name else "intel"
                        memory_type = "dedicated"
                        if vram is None:
                            vram = 2  # Fallback
                    
                    gpus.append(GPUInfo(
                        name=name,
                        vram_gb=vram if vram and vram > 0 else 2,
                        device_id="mac-gpu-0",
                        vendor=vendor,
                        memory_type=memory_type
                    ))
                    print(f"🎮 GPU detected via system_profiler: {name} | {vram}GB")
                    return gpus
            
        except Exception as e:
            print(f"⚠️ system_profiler detection failed: {e}")
        
        # Method 3: Fallback - If ARM64 but no chip name found, assume Apple Silicon
        try:
            if arch == "arm64":
                total_ram = psutil.virtual_memory().total // (1024 ** 3)
                gpus.append(GPUInfo(
                    name="Apple Silicon (Unknown Model)",
                    vram_gb=total_ram,
                    device_id="apple-silicon-0",
                    vendor="apple",
                    memory_type="unified"
                ))
                print(f"🍎 Apple Silicon detected (ARM64): {total_ram}GB unified memory")
                return gpus
        except Exception:
            pass
        
        return gpus

    async def _detect_gpus_linux(self) -> List[GPUInfo]:
        """Detect GPUs on Linux - Multi-GPU support"""
        gpus: List[GPUInfo] = []
        
        # Method 1: pynvml (NVIDIA, most accurate)
        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                device_count = pynvml.nvmlDeviceGetCount()
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    name = pynvml.nvmlDeviceGetName(handle)
                    if isinstance(name, bytes):
                        name = name.decode('utf-8', errors='ignore')
                    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    vram_gb = memory.total // (1024 ** 3)
                    pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
                    pci_id = pci_info.busId.decode('utf-8', errors='ignore') if pci_info.busId else None
                    gpus.append(GPUInfo(
                        name=name.strip(),
                        vram_gb=vram_gb,
                        device_id=str(i),
                        vendor="nvidia",
                        pci_id=pci_id
                    ))
                pynvml.nvmlShutdown()
                if gpus:
                    return gpus
            except Exception:
                pass
        
        # Method 2: nvidia-smi CLI
        try:
            process = await asyncio.create_subprocess_shell(
                "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await process.communicate()
            if process.returncode == 0 and stdout:
                lines = stdout.decode().strip().split('\n')
                for idx, line in enumerate(lines):
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 2 and parts[1].isdigit():
                        name, mem_mb = parts[0], int(parts[1])
                        gpus.append(GPUInfo(
                            name=name,
                            vram_gb=mem_mb // 1024,
                            device_id=str(idx),
                            vendor="nvidia"
                        ))
                if gpus:
                    return gpus
        except Exception:
            pass
        
        # Method 3: lspci for AMD/Intel
        try:
            process = await asyncio.create_subprocess_shell(
                "lspci -nn | grep -E 'VGA|3D|Display'",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await process.communicate()
            if process.returncode == 0 and stdout:
                devices = stdout.decode().strip().split('\n')
                for idx, dev in enumerate(devices):
                    if 'NVIDIA' in dev:
                        vendor, name = "nvidia", "NVIDIA GPU"
                    elif 'AMD' in dev or 'Advanced Micro Devices' in dev:
                        vendor, name = "amd", "AMD GPU"
                    elif 'Intel' in dev:
                        vendor, name = "intel", "Intel GPU"
                    else:
                        continue
                    
                    # Try to get VRAM
                    vram_gb = 2  # fallback
                    try:
                        bus_id = dev.split()[0]
                        proc2 = await asyncio.create_subprocess_shell(
                            f"lshw -c video -bus {bus_id} 2>/dev/null | grep -i 'size:' | head -1",
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE
                        )
                        out2, _ = await proc2.communicate()
                        if out2:
                            match = re.search(r'(\d+)\s*GiB', out2.decode(), re.IGNORECASE)
                            if match:
                                vram_gb = int(match.group(1))
                    except Exception:
                        pass
                    
                    gpus.append(GPUInfo(
                        name=name,
                        vram_gb=vram_gb,
                        device_id=str(idx),
                        vendor=vendor
                    ))
        except Exception:
            pass
        
        # Method 4: /sys/class/drm fallback
        try:
            for card in glob.glob("/sys/class/drm/card*/device/"):
                try:
                    vendor_path = Path(card) / "vendor"
                    name_path = Path(card) / "driver" / "module" / "name"
                    mem_path = Path(card) / "mem_info_vram_total"
                    
                    if vendor_path.exists():
                        vendor_id = open(vendor_path).read().strip()
                        vendor_map = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
                        vendor = vendor_map.get(vendor_id, "unknown")
                        
                        name = "Unknown GPU"
                        if name_path.exists():
                            name = open(name_path).read().strip().replace('_', ' ').title()
                        
                        vram_gb = 2
                        if mem_path.exists():
                            vram_bytes = int(open(mem_path).read().strip())
                            vram_gb = max(1, vram_bytes // (1024 ** 3))
                        
                        device_id = card.split('/')[-2].replace('card', '')
                        gpus.append(GPUInfo(name=name, vram_gb=vram_gb, device_id=device_id, vendor=vendor))
                except Exception:
                    continue
        except Exception:
            pass
        
        return gpus

    async def _detect_gpus_windows(self) -> List[GPUInfo]:
        """Detect GPUs on Windows via PowerShell"""
        gpus: List[GPUInfo] = []
        
        try:
            ps_script = """
            Get-WmiObject Win32_VideoController | Where-Object {$_.AdapterRAM -gt 0} | ForEach-Object {
                $name = $_.Name;
                $ram = $_.AdapterRAM;
                $vramGB = [Math]::Floor($ram / 1GB);
                Write-Output "$name|$vramGB"
            }
            """
            process = await asyncio.create_subprocess_shell(
                f"powershell -NoProfile -Command \"{ps_script}\"",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                shell=True
            )
            stdout, _ = await process.communicate()
            if process.returncode == 0 and stdout:
                lines = stdout.decode().strip().split('\n')
                for idx, line in enumerate(lines):
                    if '|' in line:
                        parts = line.rsplit('|', 1)
                        if len(parts) == 2 and parts[1].isdigit():
                            name, vram = parts[0].strip(), int(parts[1])
                            name_lower = name.lower()
                            vendor = "nvidia" if "nvidia" in name_lower else \
                                     "amd" if "amd" in name_lower or "radeon" in name_lower else \
                                     "intel" if "intel" in name_lower else "unknown"
                            gpus.append(GPUInfo(
                                name=name,
                                vram_gb=vram,
                                device_id=str(idx),
                                vendor=vendor
                            ))
        except Exception as e:
            print(f"⚠️ Windows GPU detection error: {e}")
        
        return gpus

    def _generate_docker_gpu_flag(self, gpus: List[GPUInfo], system: str) -> str:
        """Generate Docker --gpus flag (platform-aware)"""
        if not gpus:
            return ""
        
        if system == "Darwin":
            # Docker Desktop on macOS doesn't support --gpus
            print("🍎 macOS: Docker GPU passthrough not supported; use native Metal execution")
            return ""
        
        if system == "Linux":
            # NVIDIA: use nvidia-container-toolkit
            nvidia_gpus = [g for g in gpus if g.vendor == "nvidia"]
            if nvidia_gpus:
                device_ids = ','.join(g.device_id for g in nvidia_gpus)
                return f'--gpus "device={device_ids}"'
            # AMD: ROCm support (optional, advanced)
            amd_gpus = [g for g in gpus if g.vendor == "amd"]
            if amd_gpus:
                return '--gpus "capabilities=utility"'  # Basic ROCm flag
            return ""
        
        if system == "Windows":
            # WSL2 + NVIDIA support
            nvidia_gpus = [g for g in gpus if g.vendor == "nvidia"]
            if nvidia_gpus:
                device_ids = ','.join(g.device_id for g in nvidia_gpus)
                return f'--gpus "device={device_ids}"'
            return ""
        
        return ""

    # ==================== SETUP METHODS ====================
    
    async def _setup_native_macos(self):
        """Prepare macOS for native GPU execution (Metal)"""
        print("🍎 Setting up native macOS environment...")
        try:
            # Check for Python packages needed for Metal
            process = await asyncio.create_subprocess_shell(
                "python3 -c 'import torch; print(torch.backends.mps.is_available())' 2>/dev/null || echo 'not_installed'",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, _ = await process.communicate()
            if "not_installed" in stdout.decode() or "False" in stdout.decode():
                print("⚠️ PyTorch with Metal not found. Install with:")
                print("   pip3 install torch torchvision torchaudio")
        except Exception as e:
            print(f"⚠️ macOS setup warning: {e}")

    async def _setup_docker(self, dockerfile: str, gpu_flag: str) -> bool:
        """Save Dockerfile and build image"""
        try:
            docker_path = Path("Dockerfile.ortcloud")
            with open(docker_path, "w") as f:
                f.write(dockerfile)
            print(f"📄 Dockerfile saved to {docker_path}")

            # Build command
            build_cmd = f"docker build -t ortcloud-node -f {docker_path} ."
            process = await asyncio.create_subprocess_shell(
                build_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            if process.returncode != 0:
                print(f"❌ Docker build failed:\n{stderr.decode()}")
                return False

            print("✅ Docker image built successfully.")
            return True
        except Exception as e:
            print(f"❌ Docker setup failed: {e}")
            return False

    async def _run_setup_commands(self, commands: List[str]) -> bool:
        """Run setup commands concurrently"""
        if not commands:
            return True
            
        print(f"⚙️ Running {len(commands)} setup commands...")
        tasks = [self._run_shell_command(cmd) for cmd in commands]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        success_count = 0
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                print(f"⚠️ Command '{commands[i]}' failed: {res}")
            else:
                print(f"✅ Command '{commands[i][:50]}...' completed.")
                success_count += 1
        
        # Return True if at least half succeeded
        return success_count >= len(commands) // 2

    async def _run_shell_command(self, command: str):
        """Run a shell command asynchronously"""
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"Command failed: {stderr.decode()[:200]}")
        return stdout.decode()

    async def _configure_nginx(self, domain: str) -> bool:
        """Configure Nginx with the provided domain"""
        if self.system == "Darwin":
            print("🍎 Skipping Nginx setup on macOS (use native or Docker Desktop)")
            return True
            
        try:
            nginx_config = f"""server {{
    listen 80;
    server_name {domain} www.{domain};

    location / {{
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }}

    location /health {{
        access_log off;
        return 200 "OK\\n";
        add_header Content-Type text/plain;
    }}
}}
"""
            # Check if we have permission to write to nginx dirs
            nginx_available = Path(f"/etc/nginx/sites-available/{domain}")
            nginx_enabled = Path(f"/etc/nginx/sites-enabled/{domain}")
            
            if os.geteuid() != 0:
                print("⚠️ Not running as root; skipping system Nginx config")
                print(f"💡 Manual config saved to: {self.config_path.parent / 'nginx_ortcloud.conf'}")
                with open(self.config_path.parent / 'nginx_ortcloud.conf', 'w') as f:
                    f.write(nginx_config)
                return True
            
            nginx_available.parent.mkdir(parents=True, exist_ok=True)
            with open(nginx_available, "w") as f:
                f.write(nginx_config)

            # Enable site
            if nginx_enabled.exists() or nginx_enabled.is_symlink():
                nginx_enabled.unlink()
            nginx_enabled.symlink_to(nginx_available)

            # Test config
            test = await asyncio.create_subprocess_shell(
                "nginx -t",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            _, stderr = await test.communicate()
            if test.returncode != 0:
                print(f"❌ Nginx config test failed: {stderr.decode()}")
                return False

            # Reload
            reload = await asyncio.create_subprocess_shell(
                "systemctl reload nginx 2>/dev/null || service nginx reload 2>/dev/null || nginx -s reload",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            await reload.communicate()
            
            print(f"✅ Nginx configured for domain: {domain}")
            return True
        except Exception as e:
            print(f"⚠️ Nginx configuration skipped: {e}")
            return True  # Non-fatal

    def _save_config_file(self, data: Dict[str, Any]):
        """Save configuration to YAML file"""
        # Remove non-serializable fields
        clean_data = {k: v for k, v in data.items() if not k.startswith('_')}
        
        with open(self.config_path, "w") as f:
            yaml.dump(clean_data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        print(f"💾 Configuration saved to {self.config_path}")


# ==================== USAGE EXAMPLE ====================

async def main():
    """Example usage"""
    orchestrator = OrtcloudAutoConfigure(
        config_path="configure.yaml",
        server_url="https://main.ortcloud.space/api"
    )

    print("🚀 Starting Ortcloud AutoConfigure...")
    is_ready = await orchestrator._gather_hardware_specs()

    print(is_ready)
    return 0

    if is_ready:
        print("\n✅ System is ready to operate!")
        # Load config if needed:
        # with open("configure.yaml") as f: config = yaml.safe_load(f)
    else:
        print("\n❌ System configuration failed.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
