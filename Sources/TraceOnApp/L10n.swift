// L10n.swift — Lightweight runtime English / Simplified Chinese localization.

import Combine
import Foundation

enum AppLanguage: String, CaseIterable, Identifiable {
    case system
    case en
    case zh

    var id: String { rawValue }

    var resolvedIsChinese: Bool {
        switch self {
        case .system:
            return Locale.preferredLanguages.first?.hasPrefix("zh") == true
        case .en:
            return false
        case .zh:
            return true
        }
    }

    var menuTitle: String {
        switch self {
        case .system: return L10n.s("跟随系统", "Follow System")
        case .en: return "English"
        case .zh: return "简体中文"
        }
    }
}

@MainActor
final class L10n: ObservableObject {
    static let shared = L10n()
    nonisolated private static let key = "appLanguage"

    @Published var preference: AppLanguage {
        didSet {
            guard oldValue != preference else { return }
            UserDefaults.standard.set(preference.rawValue, forKey: Self.key)
        }
    }

    var isChinese: Bool { preference.resolvedIsChinese }

    private init() {
        let saved = UserDefaults.standard.string(forKey: Self.key)
        preference = saved.flatMap(AppLanguage.init(rawValue:)) ?? .system
    }

    nonisolated static func s(_ zh: String, _ en: String) -> String {
        let raw = UserDefaults.standard.string(forKey: key)
        let pref = raw.flatMap(AppLanguage.init(rawValue:)) ?? .system
        return pref.resolvedIsChinese ? zh : en
    }

    static func toggle() {
        shared.preference = shared.isChinese ? .en : .zh
    }
}
