#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use nvkmd_wddm::native::{Adapter, Memory, VirtualAddress};
    let adapter = Adapter::enumerate()?
        .into_iter()
        .find(|a| a.identity().vendor_id == 0x10de)
        .ok_or("NVIDIA adapter missing")?;
    let device = adapter.create_device()?;
    for (size, alignment) in [(65536, 65536), (2097152, 2097152)] {
        for requested_kind in [6, 8] {
            let (memory, kind) = Memory::nvidia_tiled(
                &device,
                size,
                alignment,
                requested_kind,
                0x50,
            )?;
            let mut va =
                VirtualAddress::reserve(&device, size, alignment, None)?;
            let binding = va.bind(&memory, 0, 0, size)?;
            binding.paging_point().wait(5_000_000_000)?;
            memory.make_resident()?.wait(5_000_000_000)?;
            println!("compression_allocation size={} alignment={} requested_kind={} kind={} gpuva=0x{:x} resident=true gpu_commands_executed=false", size, alignment, requested_kind, kind, binding.address());
        }
    }
    let (mut host, kind) = Memory::nvidia_host(&device, 65536)?;
    let pattern: Vec<u8> = (0..65536).map(|i| (i * 37 + 19) as u8).collect();
    host.write(0, &pattern)?;
    let mut readback = vec![0; pattern.len()];
    host.read(0, &mut readback)?;
    assert_eq!(readback, pattern);
    assert_eq!(kind, 6);
    println!("host_allocation size=65536 kind=6 roundtrip_bytes=65536 matched=true gpu_commands_executed=false");
    Ok(())
}

#[cfg(not(windows))]
fn main() {}
