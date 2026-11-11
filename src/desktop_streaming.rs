use crate::session::application::ApplicationConfig;
use crate::session::stream::DesktopMode;
use std::env;
use std::time::Duration;
use tokio::runtime;
const DESKTOP_BOXART: &[u8] = include_bytes!("../assets/desktop-boxart.png");
const KWIN_DBUS_NAME: &str = "org.kde.KWin";
const PORTAL_DBUS_NAME: &str = "org.freedesktop.portal.Desktop";
const KDE_PORTAL_DBUS_NAME: &str = "org.freedesktop.impl.portal.desktop.kde";
fn environment_suggests_kde() -> bool {
	let desktop = env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
	if !desktop.is_empty() {
		return desktop.to_lowercase().contains("kde");
	}
	let Some(runtime_dir) = env::var_os("XDG_RUNTIME_DIR").map(std::path::PathBuf::from) else {
		return false;
	};
	runtime_dir.join("kwin_wayland").exists() || has_wayland_socket(&runtime_dir)
}
fn has_wayland_socket(runtime_dir: &std::path::Path) -> bool {
	let Ok(entries) = std::fs::read_dir(runtime_dir) else {
		return false;
	};
	entries.flatten().any(|entry| {
		entry
			.file_name()
			.to_str()
			.is_some_and(|name| name.starts_with("wayland-") && !name.ends_with(".lock"))
	})
}
async fn desktop_capture_supported() -> Option<bool> {
	let connection = zbus::Connection::session().await.ok()?;
	async fn has_name(connection: &zbus::Connection, name: &str) -> Option<bool> {
		let proxy = zbus::Proxy::new(
			connection,
			"org.freedesktop.DBus",
			"/org/freedesktop/DBus",
			"org.freedesktop.DBus",
		)
		.await
		.ok()?;
		let owned: bool = proxy.call("NameHasOwner", &(name,)).await.ok()?;
		Some(owned)
	}
	let kwin = has_name(&connection, KWIN_DBUS_NAME).await?;
	let portal = has_name(&connection, PORTAL_DBUS_NAME).await?;
	let kde_portal = has_name(&connection, KDE_PORTAL_DBUS_NAME).await?;
	Some(kwin && (portal || kde_portal))
}
pub fn detect_desktop_session() -> bool {
	let probe = || async {
		match tokio::time::timeout(Duration::from_secs(2), desktop_capture_supported()).await {
			Ok(Some(true)) => true,
			Ok(Some(false)) | Ok(None) | Err(_) => false,
		}
	};
	if runtime::Handle::try_current().is_ok() {
		return std::thread::spawn(move || {
			let Ok(runtime) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
				return false;
			};
			runtime.block_on(probe())
		})
		.join()
		.unwrap_or(false);
	}
	let Ok(runtime) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
		return false;
	};
	runtime.block_on(probe())
}
pub async fn desktop_exposed(mode: DesktopMode) -> bool {
	let captured = || async {
		matches!(
			tokio::time::timeout(Duration::from_secs(2), desktop_capture_supported()).await,
			Ok(Some(true))
		)
	};
	match mode {
		DesktopMode::On => captured().await,
		DesktopMode::Auto => environment_suggests_kde() && captured().await,
		DesktopMode::Off => false,
	}
}
fn desktop_boxart_path() -> Option<std::path::PathBuf> {
	let dir = env::temp_dir().join(format!("moonshine-desktop-boxart-{}", std::process::id()));
	std::fs::create_dir_all(&dir).ok()?;
	let path = dir.join("desktop.png");
	if !path.exists() {
		std::fs::write(&path, DESKTOP_BOXART).ok()?;
	}
	Some(path)
}
pub fn desktop_application() -> ApplicationConfig {
	ApplicationConfig {
		title: "Desktop".to_string(),
		boxart: desktop_boxart_path(),
		command: Vec::new(),
		working_directory: None,
		pre_command: Vec::new(),
		post_command: Vec::new(),
		stdout: None,
		stderr: None,
		launch_timeout_secs: 2,
		desktop: true,
		steam_integration: false,
		env: Default::default(),
		profile: None,
		host_gamepads: false,
		store: None,
		stream_limits: Default::default(),
	}
}
pub fn inject_desktop_app(config: &mut crate::config::Config) {
	inject_desktop_app_with(config, detect_desktop_session);
}
pub fn inject_desktop_app_with(config: &mut crate::config::Config, detect: impl Fn() -> bool) {
	match config.stream.desktop {
		DesktopMode::On => {
			if detect() {
				tracing::info!("Desktop streaming enabled by configuration.");
				config.applications.push(desktop_application());
			} else {
				tracing::warn!(
					"Desktop streaming is enabled ('On') but no KDE Plasma session with the \
					 capture portal was found; the Desktop entry is not exposed."
				);
			}
		},
		DesktopMode::Auto => {
			if desktop_streaming_supported_with(detect) {
				tracing::info!("KDE Plasma Wayland session detected — exposing Desktop streaming.");
				config.applications.push(desktop_application());
			} else {
				tracing::debug!("No KDE Plasma Wayland session detected — Desktop streaming disabled.");
			}
		},
		DesktopMode::Off => {},
	}
}
fn desktop_streaming_supported_with(detect: impl Fn() -> bool) -> bool {
	environment_suggests_kde() && detect()
}
#[cfg(test)]
mod tests {
	use super::*;
	#[test]
	fn environment_detection_uses_xdg_current_desktop_when_set() {
		let _lock = crate::test_support::env_lock();
		let previous = env::var_os("XDG_CURRENT_DESKTOP");
		let previous_runtime = env::var_os("XDG_RUNTIME_DIR");
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "KDE") };
		assert!(environment_suggests_kde());
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "kde-plasma") };
		assert!(environment_suggests_kde());
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "GNOME") };
		assert!(!environment_suggests_kde());
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "") };
		let scratch = env::temp_dir().join("moonshine-test-no-kwin");
		std::fs::create_dir_all(&scratch).unwrap();
		unsafe { env::set_var("XDG_RUNTIME_DIR", &scratch) };
		assert!(!environment_suggests_kde());
		match previous {
			Some(value) => unsafe { env::set_var("XDG_CURRENT_DESKTOP", value) },
			None => unsafe { env::remove_var("XDG_CURRENT_DESKTOP") },
		}
		match previous_runtime {
			Some(value) => unsafe { env::set_var("XDG_RUNTIME_DIR", value) },
			None => unsafe { env::remove_var("XDG_RUNTIME_DIR") },
		}
	}
	#[test]
	fn environment_detection_falls_back_to_kwin_socket() {
		let _lock = crate::test_support::env_lock();
		let previous_desktop = env::var_os("XDG_CURRENT_DESKTOP");
		let previous_runtime = env::var_os("XDG_RUNTIME_DIR");
		let scratch = env::temp_dir().join("moonshine-test-kwin-socket");
		std::fs::create_dir_all(&scratch).unwrap();
		std::fs::write(scratch.join("kwin_wayland"), "").unwrap();
		unsafe { env::remove_var("XDG_CURRENT_DESKTOP") };
		unsafe { env::set_var("XDG_RUNTIME_DIR", &scratch) };
		assert!(environment_suggests_kde());
		match previous_desktop {
			Some(value) => unsafe { env::set_var("XDG_CURRENT_DESKTOP", value) },
			None => unsafe { env::remove_var("XDG_CURRENT_DESKTOP") },
		}
		match previous_runtime {
			Some(value) => unsafe { env::set_var("XDG_RUNTIME_DIR", value) },
			None => unsafe { env::remove_var("XDG_RUNTIME_DIR") },
		}
	}
	#[test]
	fn desktop_boxart_is_written_and_readable() {
		let path = desktop_boxart_path().expect("boxart path");
		assert!(path.is_file());
		let bytes = std::fs::read(&path).expect("boxart readable");
		assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
		assert_eq!(bytes.len(), DESKTOP_BOXART.len());
	}
	fn test_config(mode: DesktopMode) -> crate::config::Config {
		crate::config::Config {
			applications: Vec::new(),
			application_scanners: Vec::new(),
			stream: crate::session::stream::StreamConfig {
				desktop: mode,
				..Default::default()
			},
			..Default::default()
		}
	}
	#[tokio::test]
	async fn desktop_exposed_off_mode_is_always_false() {
		assert!(!desktop_exposed(DesktopMode::Off).await);
	}
	#[test]
	fn inject_off_mode_never_exposes_desktop() {
		for detect in [true, false] {
			let mut config = test_config(DesktopMode::Off);
			inject_desktop_app_with(&mut config, move || detect);
			assert!(
				config.applications.is_empty(),
				"Off must not expose the Desktop entry (detect={detect})"
			);
		}
	}
	#[test]
	fn inject_on_mode_requires_detection() {
		let mut config = test_config(DesktopMode::On);
		inject_desktop_app_with(&mut config, || false);
		assert!(config.applications.is_empty(), "On without detection must not expose");
		let mut config = test_config(DesktopMode::On);
		inject_desktop_app_with(&mut config, || true);
		assert_eq!(config.applications.len(), 1, "On with detection must expose");
		assert!(config.applications[0].desktop);
		assert_eq!(config.applications[0].title, "Desktop");
	}
	#[test]
	fn inject_auto_mode_needs_kde_environment_and_detection() {
		let _lock = crate::test_support::env_lock();
		let previous_desktop = env::var_os("XDG_CURRENT_DESKTOP");
		let previous_runtime = env::var_os("XDG_RUNTIME_DIR");
		let scratch = env::temp_dir().join("moonshine-test-auto-mode");
		std::fs::create_dir_all(&scratch).unwrap();
		unsafe { env::set_var("XDG_RUNTIME_DIR", &scratch) };
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "GNOME") };
		let mut config = test_config(DesktopMode::Auto);
		inject_desktop_app_with(&mut config, || true);
		assert!(
			config.applications.is_empty(),
			"Auto with non-KDE environment must not expose"
		);
		unsafe { env::set_var("XDG_CURRENT_DESKTOP", "KDE") };
		let mut config = test_config(DesktopMode::Auto);
		inject_desktop_app_with(&mut config, || true);
		assert_eq!(config.applications.len(), 1, "Auto with KDE + detection must expose");
		let mut config = test_config(DesktopMode::Auto);
		inject_desktop_app_with(&mut config, || false);
		assert!(
			config.applications.is_empty(),
			"Auto with KDE but failed detection must not expose"
		);
		match previous_desktop {
			Some(value) => unsafe { env::set_var("XDG_CURRENT_DESKTOP", value) },
			None => unsafe { env::remove_var("XDG_CURRENT_DESKTOP") },
		}
		match previous_runtime {
			Some(value) => unsafe { env::set_var("XDG_RUNTIME_DIR", value) },
			None => unsafe { env::remove_var("XDG_RUNTIME_DIR") },
		}
	}
	#[test]
	fn inject_appends_to_existing_application_list() {
		let mut config = test_config(DesktopMode::On);
		config
			.applications
			.push(crate::session::application::ApplicationConfig {
				title: "Existing".to_string(),
				desktop: false,
				..Default::default()
			});
		inject_desktop_app_with(&mut config, || true);
		assert_eq!(config.applications.len(), 2);
		assert_eq!(config.applications[0].title, "Existing");
		assert_eq!(config.applications[1].title, "Desktop");
	}
}
