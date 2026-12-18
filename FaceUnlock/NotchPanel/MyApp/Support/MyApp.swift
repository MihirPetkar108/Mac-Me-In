import SwiftUI

@main
struct MyApp: App {

    @NSApplicationDelegateAdaptor(AppDelegate.self)
    var appDelegate

    var body: some Scene {
        Settings {
            SettingsView(appDelegate: appDelegate)
        }
        .defaultSize(width: 480, height: 620)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .appSettings) {
                SettingsLink {
                    Label("Settings…", systemImage: "gearshape")
                }
                .simultaneousGesture(
                    TapGesture().onEnded {
                        SettingsWindowActivation.requestFocus()
                    }
                )
            }
        }
    }
}
