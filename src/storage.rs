//! Cross-platform key-value persistence layer:
//! - WebAssembly (`wasm32`): browser `localStorage` via the `incremental_traffic_storage`
//!   plugin registered in `index.html`.
//! - Native desktop: atomic JSON/text files inside the user's application data directory.
//! - Unit tests: in-memory or temporary-directory backends with zero side effects.

#[cfg(test)]
use std::cell::RefCell;
#[cfg(test)]
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

/// Storage key for the single active-game autosave slot.
pub const GAME_SAVE_KEY: &str = "incremental_traffic.save.v1";
/// Storage key for persistent user preferences and cheats configuration.
pub const SETTINGS_SAVE_KEY: &str = "incremental_traffic.settings.v1";

/// Minimal synchronous key-value persistence abstraction.
pub trait Storage {
    fn get(&self, key: &str) -> Option<String>;
    fn set(&self, key: &str, value: &str) -> bool;
    #[allow(dead_code)]
    fn remove(&self, key: &str) -> bool;
}

/// Returns the platform's default persistent storage backend.
pub fn default_storage() -> PlatformStorage {
    PlatformStorage::default()
}

/// In-memory storage backend for deterministic unit tests.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct MemoryStorage {
    entries: RefCell<HashMap<String, String>>,
}

#[cfg(test)]
impl MemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(test)]
impl Storage for MemoryStorage {
    fn get(&self, key: &str) -> Option<String> {
        self.entries.borrow().get(key).cloned()
    }

    fn set(&self, key: &str, value: &str) -> bool {
        self.entries
            .borrow_mut()
            .insert(key.to_owned(), value.to_owned());
        true
    }

    fn remove(&self, key: &str) -> bool {
        self.entries.borrow_mut().remove(key).is_some()
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_backend {
    use super::Storage;

    #[link(wasm_import_module = "env")]
    extern "C" {
        fn incremental_traffic_storage_set(
            key_ptr: *const u8,
            key_len: usize,
            val_ptr: *const u8,
            val_len: usize,
        ) -> i32;
        fn incremental_traffic_storage_get_len(key_ptr: *const u8, key_len: usize) -> i32;
        fn incremental_traffic_storage_get_copy(dst_ptr: *mut u8, dst_len: usize);
        fn incremental_traffic_storage_remove(key_ptr: *const u8, key_len: usize) -> i32;
    }

    #[no_mangle]
    pub extern "C" fn incremental_traffic_storage_crate_version() -> u32 {
        1
    }

    /// Browser `localStorage` backend bridged through `index.html`.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct PlatformStorage;

    impl Storage for PlatformStorage {
        fn get(&self, key: &str) -> Option<String> {
            let byte_len = unsafe { incremental_traffic_storage_get_len(key.as_ptr(), key.len()) };
            if byte_len < 0 {
                return None;
            }
            let len = byte_len as usize;
            if len == 0 {
                unsafe { incremental_traffic_storage_get_copy(std::ptr::null_mut(), 0) };
                return Some(String::new());
            }
            let mut buf = vec![0u8; len];
            unsafe { incremental_traffic_storage_get_copy(buf.as_mut_ptr(), len) };
            String::from_utf8(buf).ok()
        }

        fn set(&self, key: &str, value: &str) -> bool {
            let rc = unsafe {
                incremental_traffic_storage_set(
                    key.as_ptr(),
                    key.len(),
                    value.as_ptr(),
                    value.len(),
                )
            };
            rc != 0
        }

        fn remove(&self, key: &str) -> bool {
            let rc = unsafe { incremental_traffic_storage_remove(key.as_ptr(), key.len()) };
            rc != 0
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_backend {
    use super::{fs, Path, PathBuf, Storage};

    /// Local filesystem storage backend for native desktop builds.
    #[derive(Debug, Clone)]
    pub struct FileStorage {
        dir: PathBuf,
    }

    impl FileStorage {
        pub fn new(dir: PathBuf) -> Self {
            Self { dir }
        }

        pub fn default_app_dir() -> PathBuf {
            let base = if cfg!(target_os = "windows") {
                std::env::var_os("LOCALAPPDATA")
                    .or_else(|| std::env::var_os("APPDATA"))
                    .map(PathBuf::from)
            } else if cfg!(target_os = "macos") {
                std::env::var_os("HOME")
                    .map(|h| PathBuf::from(h).join("Library").join("Application Support"))
            } else {
                std::env::var_os("XDG_DATA_HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
                    .or_else(|| {
                        std::env::var_os("HOME")
                            .map(|h| PathBuf::from(h).join(".local").join("share"))
                    })
            };

            match base {
                Some(root) => root.join("incremental-traffic"),
                None => PathBuf::from(".incremental-traffic"),
            }
        }

        fn path_for_key(&self, key: &str) -> PathBuf {
            let file_name = match key {
                super::GAME_SAVE_KEY => "save.json".to_owned(),
                super::SETTINGS_SAVE_KEY => "settings.json".to_owned(),
                other => {
                    let sanitized: String = other
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                                c
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    format!("{sanitized}.json")
                }
            };
            self.dir.join(file_name)
        }
    }

    impl Default for FileStorage {
        fn default() -> Self {
            Self::new(Self::default_app_dir())
        }
    }

    impl Storage for FileStorage {
        fn get(&self, key: &str) -> Option<String> {
            let path = self.path_for_key(key);
            fs::read_to_string(path).ok()
        }

        fn set(&self, key: &str, value: &str) -> bool {
            if fs::create_dir_all(&self.dir).is_err() {
                return false;
            }
            let target = self.path_for_key(key);
            let tmp = temp_path_near(&target);
            if fs::write(&tmp, value.as_bytes()).is_err() {
                let _ = fs::remove_file(&tmp);
                return false;
            }
            if fs::rename(&tmp, &target).is_err() {
                // On Windows, rename fails if destination already exists on older filesystems.
                let _ = fs::remove_file(&target);
                if fs::rename(&tmp, &target).is_err() {
                    let _ = fs::remove_file(&tmp);
                    return false;
                }
            }
            true
        }

        fn remove(&self, key: &str) -> bool {
            let path = self.path_for_key(key);
            match fs::remove_file(path) {
                Ok(()) => true,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            }
        }
    }

    fn temp_path_near(target: &Path) -> PathBuf {
        let mut os = target.as_os_str().to_os_string();
        os.push(format!(".tmp.{}", std::process::id()));
        PathBuf::from(os)
    }

    pub type PlatformStorage = FileStorage;
}

#[cfg(all(not(target_arch = "wasm32"), test))]
pub use native_backend::FileStorage;
#[cfg(not(target_arch = "wasm32"))]
pub use native_backend::PlatformStorage;
#[cfg(target_arch = "wasm32")]
pub use wasm_backend::PlatformStorage;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_storage_round_trips_and_removes_keys() {
        let store = MemoryStorage::new();
        assert_eq!(store.get(GAME_SAVE_KEY), None);
        assert!(store.set(GAME_SAVE_KEY, "{\"version\":1}"));
        assert_eq!(store.get(GAME_SAVE_KEY).as_deref(), Some("{\"version\":1}"));
        assert!(store.set(GAME_SAVE_KEY, "{\"version\":2}"));
        assert_eq!(store.get(GAME_SAVE_KEY).as_deref(), Some("{\"version\":2}"));
        assert!(store.remove(GAME_SAVE_KEY));
        assert_eq!(store.get(GAME_SAVE_KEY), None);
    }

    #[test]
    fn file_storage_writes_reads_and_overwrites_atomically() {
        let uniq = format!(
            "incremental_traffic_storage_test_{}_{}",
            std::process::id(),
            macroquad::miniquad::date::now().to_bits()
        );
        let dir = std::env::temp_dir().join(uniq);
        let store = FileStorage::new(dir.clone());

        assert_eq!(store.get(GAME_SAVE_KEY), None);
        assert!(store.set(GAME_SAVE_KEY, "{\"seed\":\"harbor-7\"}"));
        assert_eq!(
            store.get(GAME_SAVE_KEY).as_deref(),
            Some("{\"seed\":\"harbor-7\"}")
        );

        assert!(store.set(GAME_SAVE_KEY, "{\"seed\":\"cedar-42\"}"));
        assert_eq!(
            store.get(GAME_SAVE_KEY).as_deref(),
            Some("{\"seed\":\"cedar-42\"}")
        );

        assert!(store.remove(GAME_SAVE_KEY));
        assert_eq!(store.get(GAME_SAVE_KEY), None);
        let _ = fs::remove_dir_all(&dir);
    }
}
