import AppKit
import SwiftUI

/// Plinth macOS design tokens and controls adapted from `/Users/markus/GIT/plinth`.
enum PlinthDesign {
    // MARK: - Brand & Semantic Colors

    /// Primary Plinth brand purple (`#643BE0`, AppAccent).
    static let purple = Color(red: 100.0 / 255.0, green: 59.0 / 255.0, blue: 224.0 / 255.0)
    static let primaryAction = purple

    /// Exact Display P3 fill used by the iOS/macOS `Plinth.icon` Liquid Glass icon.
    static let iconPurple = Color(.displayP3, red: 0.37647, green: 0.18431, blue: 0.89412)

    /// High-contrast accent text color (`#643BE0` light, `#A491FF` dark).
    static let accentText = adaptiveColor(
        light: NSColor(srgbRed: 100.0 / 255.0, green: 59.0 / 255.0, blue: 224.0 / 255.0, alpha: 1.0),
        dark: NSColor(srgbRed: 164.0 / 255.0, green: 145.0 / 255.0, blue: 255.0 / 255.0, alpha: 1.0)
    )

    /// Destructive / error coral (`#EB363A` light, `#FF575C` dark).
    static let coral = adaptiveColor(
        light: NSColor(srgbRed: 235.0 / 255.0, green: 54.0 / 255.0, blue: 58.0 / 255.0, alpha: 1.0),
        dark: NSColor(srgbRed: 255.0 / 255.0, green: 87.0 / 255.0, blue: 92.0 / 255.0, alpha: 1.0)
    )
    static let error = coral

    /// Semantic success green (`#34C94D` light, `#4CE566` dark).
    static let success = adaptiveColor(
        light: NSColor(srgbRed: 52.0 / 255.0, green: 201.0 / 255.0, blue: 77.0 / 255.0, alpha: 1.0),
        dark: NSColor(srgbRed: 76.0 / 255.0, green: 229.0 / 255.0, blue: 102.0 / 255.0, alpha: 1.0)
    )

    /// Semantic warning orange (`#FD8821`).
    static let warning = Color(red: 253.0 / 255.0, green: 136.0 / 255.0, blue: 33.0 / 255.0)

    /// Secondary teal (`#05BD9C`).
    static let teal = Color(red: 5.0 / 255.0, green: 189.0 / 255.0, blue: 156.0 / 255.0)

    /// Secondary cyan highlight.
    static let cyan = Color(red: 0.40, green: 0.80, blue: 0.89)

    /// 3D viewport backdrop matching Plinth's `ColorPalette.modelBackground` (`#0E1314`).
    static let viewportBackground = Color(red: 14.0 / 255.0, green: 19.0 / 255.0, blue: 20.0 / 255.0)

    // MARK: - Neutral Adaptive Colors

    static let text = Color(nsColor: .labelColor)
    static let secondaryText = Color(nsColor: .secondaryLabelColor)
    static let tertiaryText = Color(nsColor: .tertiaryLabelColor)
    static let background = Color(nsColor: .windowBackgroundColor)
    static let surface = Color(nsColor: .textBackgroundColor)
    static let separator = Color(nsColor: .separatorColor)

    /// Elevated card surface (`#FFFFFF` light, `#1D1D1D` dark).
    static let card = adaptiveColor(
        light: NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 1.0),
        dark: NSColor(srgbRed: 29.0 / 255.0, green: 29.0 / 255.0, blue: 29.0 / 255.0, alpha: 1.0)
    )

    static let cardBorder = separator.opacity(0.45)

    private static func adaptiveColor(light: NSColor, dark: NSColor) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let match = appearance.bestMatch(from: [.aqua, .darkAqua])
            return match == .darkAqua ? dark : light
        })
    }

    // MARK: - Typography

    private static let titleFontName = "Mint-Grotesk-Bold-V131"
    private static let bodyFontName = "MaisonMono-Regular"

    static let hasMintGrotesk: Bool = NSFont(name: titleFontName, size: 16) != nil
    static let hasMaisonMono: Bool = NSFont(name: bodyFontName, size: 13) != nil

    static func titleFont(_ size: CGFloat) -> Font {
        hasMintGrotesk
            ? .custom(titleFontName, size: size)
            : .system(size: size, weight: .bold, design: .default)
    }

    static func bodyFont(_ size: CGFloat) -> Font {
        hasMaisonMono
            ? .custom(bodyFontName, size: size)
            : .system(size: size, weight: .regular, design: .monospaced)
    }

    static func bodyMediumFont(_ size: CGFloat) -> Font {
        hasMaisonMono
            ? .custom(bodyFontName, size: size)
            : .system(size: size, weight: .medium, design: .monospaced)
    }

    static func monoFont(_ size: CGFloat) -> Font {
        .system(size: size, weight: .regular, design: .monospaced)
    }

    // MARK: - Geometry

    static let cornerRadius: CGFloat = 8
    static let smallCornerRadius: CGFloat = 6
    static let buttonHeight: CGFloat = 40
    static let compactButtonHeight: CGFloat = 30
}

// MARK: - Plinth Logo View

struct PlinthLogoView: View {
    enum Style {
        case badge
        case glyph
    }

    var size: CGFloat
    var style: Style = .badge

    private static let cachedImage: NSImage? = {
        if let url = Bundle.main.url(forResource: "PlinthLogo", withExtension: "png"),
           let img = NSImage(contentsOf: url) {
            return img
        }
        return nil
    }()

    var body: some View {
        switch style {
        case .badge:
            let radius = size * 0.225
            ZStack {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [
                                PlinthDesign.iconPurple.opacity(0.95),
                                PlinthDesign.purple
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .overlay {
                        RoundedRectangle(cornerRadius: radius, style: .continuous)
                            .fill(
                                LinearGradient(
                                    colors: [Color.white.opacity(0.18), Color.clear],
                                    startPoint: .top,
                                    endPoint: .center
                                )
                            )
                    }

                logoGlyph
                    .padding(size * 0.04)
            }
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(Color.white.opacity(0.22), lineWidth: max(0.75, size * 0.015))
            }
            .shadow(color: PlinthDesign.purple.opacity(size >= 40 ? 0.35 : 0.22), radius: max(2, size * 0.14), y: max(1, size * 0.04))

        case .glyph:
            logoGlyph
                .frame(width: size, height: size)
        }
    }

    @ViewBuilder
    private var logoGlyph: some View {
        if let img = Self.cachedImage {
            Image(nsImage: img)
                .resizable()
                .interpolation(.high)
                .scaledToFit()
        } else {
            Image(systemName: "cube.transparent")
                .resizable()
                .scaledToFit()
                .foregroundStyle(style == .badge ? Color.white : PlinthDesign.purple)
                .padding(size * 0.22)
        }
    }
}

// MARK: - Button Styles

struct PlinthPrimaryButtonStyle: ButtonStyle {
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        PlinthPrimaryButtonBody(configuration: configuration, compact: compact)
    }

    private struct PlinthPrimaryButtonBody: View {
        let configuration: ButtonStyle.Configuration
        let compact: Bool
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(PlinthDesign.bodyMediumFont(compact ? 11.5 : 13))
                .foregroundStyle(Color.white)
                .padding(.horizontal, compact ? 12 : 16)
                .frame(height: compact ? PlinthDesign.compactButtonHeight : PlinthDesign.buttonHeight)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .fill(PlinthDesign.purple)
                        .overlay {
                            if isHovered && isEnabled && !configuration.isPressed {
                                RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                                    .fill(Color.white.opacity(0.10))
                            }
                        }
                }
                .opacity(!isEnabled ? 0.45 : (configuration.isPressed ? 0.78 : 1.0))
                .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                .onHover { isHovered = $0 }
        }
    }
}

struct PlinthSecondaryButtonStyle: ButtonStyle {
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        PlinthSecondaryButtonBody(configuration: configuration, compact: compact)
    }

    private struct PlinthSecondaryButtonBody: View {
        let configuration: ButtonStyle.Configuration
        let compact: Bool
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(PlinthDesign.bodyFont(compact ? 11.5 : 13))
                .foregroundStyle(PlinthDesign.text)
                .padding(.horizontal, compact ? 10 : 14)
                .frame(height: compact ? PlinthDesign.compactButtonHeight : PlinthDesign.buttonHeight)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .fill(isHovered && isEnabled ? PlinthDesign.purple.opacity(0.08) : PlinthDesign.surface.opacity(0.55))
                }
                .overlay {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .strokeBorder(
                            isHovered && isEnabled ? PlinthDesign.purple.opacity(0.55) : PlinthDesign.separator.opacity(0.75),
                            lineWidth: 1
                        )
                }
                .opacity(!isEnabled ? 0.45 : (configuration.isPressed ? 0.72 : 1.0))
                .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                .onHover { isHovered = $0 }
        }
    }
}

struct PlinthDestructiveButtonStyle: ButtonStyle {
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        PlinthDestructiveButtonBody(configuration: configuration, compact: compact)
    }

    private struct PlinthDestructiveButtonBody: View {
        let configuration: ButtonStyle.Configuration
        let compact: Bool
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            let fillOpacity: Double = configuration.isPressed ? 0.22 : (isHovered && isEnabled ? 0.16 : 0.10)
            configuration.label
                .font(PlinthDesign.bodyMediumFont(compact ? 11.5 : 13))
                .foregroundStyle(PlinthDesign.coral)
                .padding(.horizontal, compact ? 10 : 14)
                .frame(height: compact ? PlinthDesign.compactButtonHeight : PlinthDesign.buttonHeight)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .fill(PlinthDesign.coral.opacity(fillOpacity))
                }
                .overlay {
                    RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                        .strokeBorder(PlinthDesign.coral.opacity(0.65), lineWidth: 1)
                }
                .opacity(isEnabled ? 1.0 : 0.45)
                .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                .onHover { isHovered = $0 }
        }
    }
}

struct PlinthToolbarButtonStyle: ButtonStyle {
    var isProminent: Bool = false
    var isActive: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        PlinthToolbarButtonBody(configuration: configuration, isProminent: isProminent, isActive: isActive)
    }

    private struct PlinthToolbarButtonBody: View {
        let configuration: ButtonStyle.Configuration
        let isProminent: Bool
        let isActive: Bool
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            let filled = isProminent || isActive
            configuration.label
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(filled ? Color.white : PlinthDesign.text)
                .padding(.horizontal, 8)
                .frame(height: 24)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                        .fill(
                            filled
                                ? PlinthDesign.purple.opacity(configuration.isPressed ? 0.80 : (isHovered ? 0.92 : 1.0))
                                : (isHovered && isEnabled ? PlinthDesign.purple.opacity(0.12) : PlinthDesign.surface.opacity(0.55))
                        )
                }
                .overlay {
                    if !filled {
                        RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                            .strokeBorder(PlinthDesign.separator.opacity(0.65), lineWidth: 0.75)
                    }
                }
                .opacity(isEnabled ? 1.0 : 0.45)
                .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                .onHover { isHovered = $0 }
        }
    }
}

struct PlinthToolbarToggleStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        PlinthToolbarToggleBody(configuration: configuration)
    }

    private struct PlinthToolbarToggleBody: View {
        let configuration: ToggleStyle.Configuration
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            let isOn = configuration.isOn
            Button {
                configuration.isOn.toggle()
            } label: {
                configuration.label
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(isOn ? Color.white : PlinthDesign.text)
                    .padding(.horizontal, 8)
                    .frame(height: 24)
                    .background {
                        RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                            .fill(
                                isOn
                                    ? PlinthDesign.purple.opacity(isHovered ? 0.92 : 1.0)
                                    : (isHovered && isEnabled ? PlinthDesign.purple.opacity(0.12) : PlinthDesign.surface.opacity(0.55))
                            )
                    }
                    .overlay {
                        if !isOn {
                            RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                                .strokeBorder(PlinthDesign.separator.opacity(0.65), lineWidth: 0.75)
                        }
                    }
                    .opacity(isEnabled ? 1.0 : 0.45)
                    .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
            }
            .buttonStyle(.plain)
            .accessibilityValue(isOn ? "On" : "Off")
            .accessibilityAddTraits(isOn ? .isSelected : [])
            .accessibilityRemoveTraits(isOn ? [] : .isSelected)
            .onHover { isHovered = $0 }
        }
    }
}

struct PlinthIconButtonStyle: ButtonStyle {
    var size: CGFloat = 26

    func makeBody(configuration: Configuration) -> some View {
        PlinthIconButtonBody(configuration: configuration, size: size)
    }

    private struct PlinthIconButtonBody: View {
        let configuration: ButtonStyle.Configuration
        let size: CGFloat
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(.system(size: max(10, size * 0.44), weight: .semibold))
                .foregroundStyle(isHovered && isEnabled ? PlinthDesign.accentText : PlinthDesign.secondaryText)
                .frame(width: size, height: size)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                        .fill(isHovered && isEnabled ? PlinthDesign.purple.opacity(0.12) : Color.clear)
                }
                .overlay {
                    if isHovered && isEnabled {
                        RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                            .strokeBorder(PlinthDesign.purple.opacity(0.35), lineWidth: 0.75)
                    }
                }
                .opacity(!isEnabled ? 0.4 : (configuration.isPressed ? 0.7 : 1.0))
                .contentShape(RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous))
                .onHover { isHovered = $0 }
        }
    }
}

struct PlinthTextButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        PlinthTextButtonBody(configuration: configuration)
    }

    private struct PlinthTextButtonBody: View {
        let configuration: ButtonStyle.Configuration
        @Environment(\.isEnabled) private var isEnabled
        @State private var isHovered = false

        var body: some View {
            configuration.label
                .font(PlinthDesign.bodyMediumFont(11.5))
                .foregroundStyle(PlinthDesign.accentText)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background {
                    RoundedRectangle(cornerRadius: PlinthDesign.smallCornerRadius, style: .continuous)
                        .fill(isHovered && isEnabled ? PlinthDesign.purple.opacity(0.10) : Color.clear)
                }
                .opacity(!isEnabled ? 0.45 : (configuration.isPressed ? 0.7 : 1.0))
                .onHover { isHovered = $0 }
        }
    }
}

// MARK: - Segmented Picker

struct PlinthSegmentedPicker<Value: Hashable>: View {
    @Binding var selection: Value
    let items: [Value]
    let label: (Value) -> String
    var compact: Bool = false

    var body: some View {
        HStack(spacing: 2) {
            ForEach(items, id: \.self) { item in
                let isSelected = (selection == item)
                Button {
                    withAnimation(.easeInOut(duration: 0.14)) {
                        selection = item
                    }
                } label: {
                    Text(label(item))
                        .font(PlinthDesign.bodyMediumFont(compact ? 10.5 : 11.5))
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)
                        .foregroundStyle(isSelected ? Color.white : PlinthDesign.secondaryText)
                        .frame(maxWidth: .infinity)
                        .frame(height: compact ? 22 : 26)
                        .background {
                            if isSelected {
                                RoundedRectangle(cornerRadius: 6.5, style: .continuous)
                                    .fill(PlinthDesign.purple)
                            }
                        }
                        .contentShape(RoundedRectangle(cornerRadius: 6.5, style: .continuous))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(isSelected ? .isSelected : [])
                .accessibilityRemoveTraits(isSelected ? [] : .isSelected)
                .accessibilityValue(isSelected ? "Selected" : "Not selected")
            }
        }
        .accessibilityElement(children: .contain)
        .padding(2)
        .background {
            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                .fill(PlinthDesign.surface.opacity(0.72))
        }
        .overlay {
            RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                .strokeBorder(PlinthDesign.separator.opacity(0.42), lineWidth: 1)
        }
    }
}

// MARK: - Badge

struct PlinthBadge: View {
    let text: String
    var icon: String? = nil
    var color: Color = PlinthDesign.purple

    var body: some View {
        HStack(spacing: 3) {
            if let icon {
                Image(systemName: icon)
                    .font(.system(size: 9, weight: .semibold))
            }
            Text(text)
                .font(PlinthDesign.bodyFont(10))
                .lineLimit(1)
        }
        .foregroundStyle(color)
        .padding(.horizontal, 7)
        .padding(.vertical, 2.5)
        .background(color.opacity(0.14), in: Capsule())
        .overlay(Capsule().strokeBorder(color.opacity(0.32), lineWidth: 0.75))
    }
}

// MARK: - Text Field Styling

struct PlinthTextFieldModifier: ViewModifier {
    var compact: Bool = false
    @FocusState private var isFocused: Bool

    func body(content: Content) -> some View {
        content
            .textFieldStyle(.plain)
            .font(PlinthDesign.bodyFont(compact ? 11 : 12))
            .focused($isFocused)
            .padding(.horizontal, compact ? 8 : 10)
            .padding(.vertical, compact ? 5 : 7)
            .background {
                RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                    .fill(PlinthDesign.surface)
            }
            .overlay {
                RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous)
                    .strokeBorder(
                        isFocused ? PlinthDesign.purple : PlinthDesign.separator.opacity(0.65),
                        lineWidth: isFocused ? 1.5 : 1
                    )
            }
    }
}

extension View {
    func plinthTextFieldStyle(compact: Bool = false) -> some View {
        modifier(PlinthTextFieldModifier(compact: compact))
    }
}
