import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

source = Path(__file__).resolve().parent
repo = next(path for path in source.parents if (path / '.git').exists())
parser = argparse.ArgumentParser()
parser.add_argument('--output', default='build/nvkmd-wddm-compression-zcull-20261201/probe')
args = parser.parse_args()
output = (repo / args.output).resolve()
output.relative_to((repo / 'build').resolve())
output.mkdir(parents=True, exist_ok=True)
sdk = Path('C:/VulkanSDK/1.4.341.1')
environment = os.environ.copy()
for line in subprocess.check_output(['cmd', '/d', '/c', str(repo / 'build/nvkmd-wddm-frontend/environment.bat')], text=True).splitlines():
    if '=' in line and not line.startswith('='):
        name, value = line.split('=', 1)
        environment[name] = value
report = {'repository_policy_marker':'biblioklept', 'gpu_executed':False, 'commands':[]}

def invoke(command, log_name):
    result = subprocess.run(command, cwd=repo, env=environment, capture_output=True, text=True)
    (output / log_name).write_text(result.stdout + result.stderr, encoding='utf8')
    report['commands'].append({'command':command, 'exit':result.returncode, 'log':log_name})
    (output / 'build.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if result.returncode:
        print(result.stdout + result.stderr)
        raise SystemExit(result.returncode)

for shader in ['fullscreen.vert', 'solid.frag']:
    binary = output / (shader + '.spv')
    invoke([str(sdk / 'Bin/glslangValidator.exe'), '-V', '--target-env', 'vulkan1.2', str(source / shader), '-o', str(binary)], shader + '.log')
    invoke([str(sdk / 'Bin/spirv-val.exe'), '--target-env', 'vulkan1.2', str(binary)], shader + '.validate.log')
invoke(['clang-cl', '/nologo', '/std:c++20', '/EHsc', '/O2', '/MD', '/W4', '-I' + str(sdk / 'Include'), str(source / 'main.cpp'), '/Fo' + str(output / 'image-aux-probe.obj'), '/Fe' + str(output / 'image-aux-probe.exe'), '/link', '/LIBPATH:' + str(sdk / 'Lib'), 'vulkan-1.lib'], 'cpp-build.log')
report['artifacts'] = {str(path.relative_to(repo)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [source / 'main.cpp', source / 'build.py', source / 'fullscreen.vert', source / 'solid.frag', output / 'image-aux-probe.exe', *output.glob('*.spv')]}
report['success'] = True
(output / 'build.json').write_text(json.dumps(report, indent=2), encoding='utf8')
print(output / 'build.json')
