//! Windows save coordination and a write-through replacement for `fsync` of a
//! directory, which Windows does not support.
use std::{io, os::windows::ffi::OsStrExt, path::Path, ptr};

use anyhow::{Context as _, Result};
use tempfile::NamedTempFile;
use windows_sys::Win32::{
    Foundation::{
        CloseHandle, HANDLE, INVALID_HANDLE_VALUE, WAIT_ABANDONED, WAIT_FAILED, WAIT_OBJECT_0,
    },
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        GetFileInformationByHandle, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        OPEN_EXISTING, SetFileAttributesW,
    },
    System::Threading::{CreateMutexW, INFINITE, ReleaseMutex, WaitForSingleObject},
};

fn extended_path(path: &Path) -> io::Result<Vec<u16>> {
    let absolute = std::path::absolute(path)?;
    let wide = absolute.as_os_str().encode_wide().collect::<Vec<_>>();
    let slash = b'\\' as u16;
    if wide.starts_with(&[slash, slash]) {
        if wide.len() >= 4 && (wide[2] == b'?' as u16 || wide[2] == b'.' as u16) && wide[3] == slash
        {
            return Ok(wide.into_iter().chain(Some(0)).collect());
        }
        return Ok(r"\\?\UNC\"
            .encode_utf16()
            .chain(wide[2..].iter().copied())
            .chain(Some(0))
            .collect());
    }
    if wide.len() >= 3
        && matches!(wide[0], 0x41..=0x5A | 0x61..=0x7A)
        && wide[1] == b':' as u16
        && wide[2] == slash
    {
        return Ok(r"\\?\".encode_utf16().chain(wide).chain(Some(0)).collect());
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        "Cannot convert path to extended-length form",
    ))
}

pub(super) struct DirLock(HANDLE);

impl Drop for DirLock {
    fn drop(&mut self) {
        unsafe {
            ReleaseMutex(self.0);
            CloseHandle(self.0);
        }
    }
}

/// A named mutex keyed to the directory's volume serial number and file ID
/// coordinates saves through different path aliases, threads, and processes.
pub(super) fn lock_directory(parent: &Path) -> Result<DirLock> {
    let path = extended_path(parent)?;
    let raw = unsafe {
        CreateFileW(
            path.as_ptr(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error())
            .context("Cannot open notebook directory for locking");
    }
    let handle = DirectoryHandle(raw);
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    if unsafe { GetFileInformationByHandle(handle.0, &mut info) } == 0 {
        return Err(io::Error::last_os_error())
            .context("Cannot identify notebook directory for locking");
    }
    let name = format!(
        r"Local\AXON.Notebook.Save.{:08x}.{:08x}.{:08x}",
        info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow
    );
    let name = name.encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let mutex = unsafe { CreateMutexW(ptr::null(), 0, name.as_ptr()) };
    if mutex.is_null() {
        return Err(io::Error::last_os_error()).context("Cannot create notebook save mutex");
    }
    match unsafe { WaitForSingleObject(mutex, INFINITE) } {
        WAIT_OBJECT_0 | WAIT_ABANDONED => Ok(DirLock(mutex)),
        WAIT_FAILED => {
            let error = io::Error::last_os_error();
            unsafe {
                CloseHandle(mutex);
            }
            Err(error).context("Cannot acquire notebook save lock")
        }
        result => {
            unsafe {
                CloseHandle(mutex);
            }
            Err(anyhow::anyhow!(
                "Unexpected wait result for notebook save lock: {result}"
            ))
        }
    }
}

struct DirectoryHandle(HANDLE);

impl Drop for DirectoryHandle {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.0);
        }
    }
}

/// Commit a staged notebook. `MOVEFILE_WRITE_THROUGH` makes the rename durable
/// before returning, matching the directory `sync_all` used on Unix.
pub(super) fn persist(file: NamedTempFile, destination: &Path, exclusive: bool) -> Result<()> {
    let (temp_file, temp_path) = file.into_parts();
    let source = extended_path(temp_path.as_ref())?;
    let target = extended_path(destination)?;
    if unsafe { SetFileAttributesW(source.as_ptr(), FILE_ATTRIBUTE_NORMAL) } == 0 {
        let error = io::Error::last_os_error();
        drop(temp_file);
        drop(temp_path);
        return Err(anyhow::anyhow!(
            "Cannot make staged notebook file a regular file: {error}"
        ));
    }
    let mut flags = MOVEFILE_WRITE_THROUGH;
    if !exclusive {
        flags |= MOVEFILE_REPLACE_EXISTING;
    }
    if unsafe { MoveFileExW(source.as_ptr(), target.as_ptr(), flags) } == 0 {
        let error = io::Error::last_os_error();
        drop(temp_file);
        drop(temp_path);
        return Err(anyhow::anyhow!(
            "Cannot {} notebook file: {error}",
            if exclusive { "create a new" } else { "replace" }
        ));
    }
    drop(temp_file);
    drop(temp_path);
    Ok(())
}
