package icu.ejapon.torahime.ui

/**
 * Pure Kotlin hierarchical symbol, number, kaomoji, and emoji catalog (JVM-testable).
 */
object SymbolCatalog {

    data class SubCategory(
        val id: String,
        val label: String,
        val columns: Int,
        val textSizeSp: Float,
        val items: List<String>
    )

    data class TopCategory(
        val id: String,
        val label: String,
        val subCategories: List<SubCategory>
    )

    val categories: List<TopCategory> = listOf(
        TopCategory(
            id = "symbols",
            label = "記号",
            subCategories = listOf(
                SubCategory(
                    id = "basic",
                    label = "基本・句読点",
                    columns = 7,
                    textSizeSp = 17f,
                    items = listOf(
                        "、", "。", "！", "？", "・", "…", "‥",
                        "ー", "〜", "～", "：", "；", "＠", "＃",
                        "＄", "％", "＆", "＊", "＋", "−", "＝",
                        "／", "＼", "｜", "＿", "＾", "｀", "゛",
                        "゜", "々", "〆", "〇", "※", "〒", "♪",
                        ".", ",", "!", "?", ":", ";", "@",
                        "#", "$", "%", "&", "*", "+", "-",
                        "=", "/", "\\", "|", "_", "^", "~",
                        "\"", "'", "`", "”", "’", "°", "℃"
                    )
                ),
                SubCategory(
                    id = "brackets",
                    label = "括弧",
                    columns = 6,
                    textSizeSp = 16.5f,
                    items = listOf(
                        "「」", "『』", "（）", "()", "【】", "［］",
                        "[]", "｛｝", "{}", "〈〉", "《》", "〔〕",
                        "＜＞", "<>", "〖〗", "〚〛", "“”", "‘’",
                        "「", "」", "『", "』", "（", "）",
                        "(", ")", "【", "】", "［", "］",
                        "[", "]", "｛", "｝", "{", "}",
                        "〈", "〉", "《", "》", "〔", "〕",
                        "＜", "＞", "<", ">", "〖", "〗"
                    )
                ),
                SubCategory(
                    id = "arrows",
                    label = "矢印",
                    columns = 7,
                    textSizeSp = 18f,
                    items = listOf(
                        "→", "←", "↑", "↓", "↔", "↕", "↩",
                        "↗", "↘", "↙", "↖", "↪", "⤴", "⤵",
                        "⇒", "⇐", "⇑", "⇓", "⇔", "⇕", "⇄",
                        "⇆", "⇅", "➔", "➜", "➤", "➡", "⬅",
                        "⬆", "⬇", "▶", "◀", "▲", "▼", "▷",
                        "◁", "△", "▽", "↻", "↺", "🔁", "🔄"
                    )
                ),
                SubCategory(
                    id = "math",
                    label = "数学・演算",
                    columns = 7,
                    textSizeSp = 17f,
                    items = listOf(
                        "＋", "−", "×", "÷", "＝", "≠", "≒",
                        "≈", "≡", "≢", "＜", "＞", "≦", "≧",
                        "≤", "≥", "≪", "≫", "±", "∓", "√",
                        "∞", "∝", "∠", "⊥", "∥", "△", "∴",
                        "∵", "∈", "∋", "⊆", "⊇", "⊂", "⊃",
                        "∪", "∩", "∅", "∀", "∃", "∑", "∏",
                        "∫", "∬", "∂", "∇", "′", "″", "‰"
                    )
                ),
                SubCategory(
                    id = "units",
                    label = "単位・通貨",
                    columns = 7,
                    textSizeSp = 15f,
                    items = listOf(
                        "¥", "￥", "$", "＄", "€", "£", "¢",
                        "₩", "₿", "％", "%", "‰", "℃", "℉",
                        "°", "′", "″", "㎜", "㎝", "㎞", "㎡",
                        "㎥", "㎎", "㎏", "㎖", "㎗", "ℓ", "㏄",
                        "㌍", "㌕", "㌦", "㌶", "㍿", "№", "℡",
                        "©", "®", "™", "§", "¶", "†", "‡"
                    )
                ),
                SubCategory(
                    id = "shapes",
                    label = "図形・星",
                    columns = 7,
                    textSizeSp = 18f,
                    items = listOf(
                        "○", "●", "◎", "◯", "〇", "□", "■",
                        "◇", "◆", "△", "▲", "▽", "▼", "◁",
                        "◀", "▷", "▶", "★", "☆", "✦", "✧",
                        "✩", "✪", "♡", "♥", "❤", "♦", "♢",
                        "♣", "♧", "♠", "♤", "♪", "♫", "♬",
                        "♩", "♭", "♯", "✓", "✔", "✗", "✘"
                    )
                ),
                SubCategory(
                    id = "deco",
                    label = "装飾・罫線",
                    columns = 7,
                    textSizeSp = 16.5f,
                    items = listOf(
                        "─", "━", "│", "┃", "┌", "┐", "└",
                        "┘", "├", "┤", "┬", "┴", "┼", "═",
                        "║", "╔", "╗", "╚", "╝", "╠", "╣",
                        "╦", "╩", "╬", "・", "▪", "▫", "◾",
                        "◽", "※", "＊", "✿", "❀", "❁", "❃",
                        "❄", "❅", "❆", "☆", "・", "〰", "━"
                    )
                ),
                SubCategory(
                    id = "greek",
                    label = "ギリシャ・学術",
                    columns = 7,
                    textSizeSp = 17f,
                    items = listOf(
                        "α", "β", "γ", "δ", "ε", "ζ", "η",
                        "θ", "ι", "κ", "λ", "μ", "ν", "ξ",
                        "ο", "π", "ρ", "σ", "τ", "υ", "φ",
                        "χ", "ψ", "ω", "Α", "Β", "Γ", "Δ",
                        "Ε", "Ζ", "Η", "Θ", "Ι", "Κ", "Λ",
                        "Μ", "Ν", "Ξ", "Ο", "Π", "Ρ", "Σ",
                        "Τ", "Υ", "Φ", "Χ", "Ψ", "Ω", "µ"
                    )
                )
            )
        ),
        TopCategory(
            id = "numbers",
            label = "数字",
            subCategories = listOf(
                SubCategory(
                    id = "numpad",
                    label = "テンキー",
                    columns = 4,
                    textSizeSp = 19f,
                    items = listOf(
                        "1", "2", "3", "+",
                        "4", "5", "6", "-",
                        "7", "8", "9", "*",
                        ".", "0", ",", "/",
                        "=", "%", ":", "#"
                    )
                ),
                SubCategory(
                    id = "circled",
                    label = "丸数字①",
                    columns = 7,
                    textSizeSp = 18f,
                    items = listOf(
                        "①", "②", "③", "④", "⑤", "⑥", "⑦",
                        "⑧", "⑨", "⑩", "⑪", "⑫", "⑬", "⑭",
                        "⑮", "⑯", "⑰", "⑱", "⑲", "⑳", "⓪",
                        "❶", "❷", "❸", "❹", "❺", "❻", "❼",
                        "❽", "❾", "❿", "⑴", "⑵", "⑶", "⑷",
                        "⑸", "⑹", "⑺", "⑻", "⑼", "⑽", "⑾",
                        "⑿"
                    )
                ),
                SubCategory(
                    id = "roman",
                    label = "ローマⅠ",
                    columns = 6,
                    textSizeSp = 17f,
                    items = listOf(
                        "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ",
                        "Ⅶ", "Ⅷ", "Ⅸ", "Ⅹ", "Ⅺ", "Ⅻ",
                        "ⅰ", "ⅱ", "ⅲ", "ⅳ", "ⅴ", "ⅵ",
                        "ⅶ", "ⅷ", "ⅸ", "ⅹ", "ⅺ", "ⅻ"
                    )
                ),
                SubCategory(
                    id = "fractions",
                    label = "分数・指数",
                    columns = 7,
                    textSizeSp = 17f,
                    items = listOf(
                        "½", "⅓", "⅔", "¼", "¾", "⅕", "⅖",
                        "⅗", "⅘", "⅙", "⅚", "⅛", "⅜", "⅝",
                        "⅞", "⁰", "¹", "²", "³", "⁴", "⁵",
                        "⁶", "⁷", "⁸", "⁹", "⁺", "⁻", "ⁿ",
                        "₀", "₁", "₂", "₃", "₄", "₅", "₆",
                        "₇", "₈", "₉"
                    )
                ),
                SubCategory(
                    id = "kanji_num",
                    label = "漢数字",
                    columns = 7,
                    textSizeSp = 17f,
                    items = listOf(
                        "一", "二", "三", "四", "五", "六", "七",
                        "八", "九", "十", "百", "千", "万", "億",
                        "兆", "〇", "零", "壱", "弐", "参", "拾"
                    )
                )
            )
        ),
        TopCategory(
            id = "kaomoji",
            label = "顔文字",
            subCategories = listOf(
                SubCategory(
                    id = "custom_ten",
                    label = "定番・追加",
                    columns = 2,
                    textSizeSp = 12f,
                    items = listOf(
                        "\"φ(･･ )ﾒﾓﾒﾓ",
                        "( - -)( _ _)ｳﾝｳﾝ",
                        "( ´=ω=)ゞﾔﾚﾔﾚ",
                        "( ´Д`)=3",
                        "((( ；ﾟДﾟ)))ｶﾞｸｶﾞｸﾌﾞﾙﾌﾞﾙ",
                        "(* ´ω`)",
                        "(*ﾟ∀ﾟ)",
                        "(-_-;)",
                        "(-д-｡)ﾉ ⌒ ﾟ ﾎﾟｨｯ",
                        "(//▽//)ｷｬｯ",
                        "(TдT)",
                        "(_･ω･)_ﾊﾞｧﾝ",
                        "(`･ω･´)",
                        "(´、･ω･)、＿/ｶﾁｬｶﾁｬｴﾝﾀｰ",
                        "(´･ω･`)",
                        "(º﹃º\u00A0)",
                        "(๑╹ω╹๑ )",
                        "(∀ﾟ)(ﾟ∀ﾟ)(ﾟ∀)ｸﾙｯｸﾙｰ",
                        "(∩ﾟДﾟ)っ))`3ﾟ)・:ﾟ,",
                        "(ゝω・)ゞﾃﾍﾍﾟﾛ",
                        "(ノ_・。)",
                        "(・∀・)",
                        "(；∀；)",
                        "(￣^￣ゞﾋﾞｼｯ",
                        "(￣△￣)",
                        "(￣▽￣)",
                        "(￣ー￣)ﾆﾔﾘ",
                        "(￣＾￣)",
                        "º(￣(ｴ)￣)ºｺﾏｯﾀｸﾏｯﾀｰ",
                        "ʕ⊙₍-. ͡ .-₎⊙ʔ",
                        "Σ(ﾟДﾟ)",
                        "ψ((( ﾟДﾟ)))ψﾀｶﾏﾙｯ",
                        "⁽˙³˙⁾",
                        "くコ:彡",
                        "・ω・",
                        "ヾ(´･∀･`)ﾉﾜﾁｮｰｲ",
                        "ﾍ(ﾟ∀ﾟﾍ)ｱﾋｬ",
                        "ﾜｸ(((o(*ﾟ∀ﾟ*)o)))ﾜｸ"
                    )
                ),
                SubCategory(
                    id = "happy",
                    label = "喜び・笑顔",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "(^^)", "(^o^)", "(*^^*)", "(≧▽≦)", "ヽ(^o^)丿", "( ´ ▽ ` )",
                        "(๑˃̵ᴗ˂̵)", "(*^▽^*)", "＼(^o^)／", "(o^^o)", "(^_−)−☆", "(●´ω｀●)"
                    )
                ),
                SubCategory(
                    id = "greet",
                    label = "挨拶・お辞儀",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "m(_ _)m", "(._.)", "(＞人＜;)", "(*- -)(*_ _)", "(*'▽'*)/", "(｡･ω･)ﾉ",
                        "∠( `°∀°)／", "よろしくお願いします", "(人 •͈ᴗ•͈)", "ヾ(･ω･`)", "( ´ ▽ ` )ﾉ", "お疲れ様です"
                    )
                ),
                SubCategory(
                    id = "surprise",
                    label = "驚き・焦り",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "(ﾟДﾟ)", "(；´∀｀)", "(゜o゜)", "∑(ﾟДﾟ)", "(；・∀・)", "Σ(･ω･ﾉ)ﾉ",
                        "(；´Д｀)", "(◎_◎;)", "w(ﾟoﾟ)w", "(°_°)", "(；▽；)", "ヾ(ﾟдﾟ)ﾉ"
                    )
                ),
                SubCategory(
                    id = "sad",
                    label = "泣き・悲しみ",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "(T_T)", "(;_;)", "(´;ω;`)", "(ToT)", "(ノД`)", "(っω<。)",
                        "(´・ω・`)", "(´･_･`)", "( ；∀；)", "(i_i)", "(-_-;)", "(´-﹏-`)"
                    )
                ),
                SubCategory(
                    id = "shy",
                    label = "照れ・好き",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "(*ﾉωﾉ)", "(〃ω〃)", "(//∇//)", "(´,,•ω•,,)♡", "(*´ω`*)", "(๑>◡<๑)",
                        "(*ﾟ∀ﾟ*)", "( ˘ ³˘)♥", "(´∩｡• ᵕ •｡∩`)", "(*/ω＼*)", "(≧∀≦)", "(๑˃̵ᴗ˂̵)و"
                    )
                ),
                SubCategory(
                    id = "angry",
                    label = "怒り・ジト目",
                    columns = 3,
                    textSizeSp = 13f,
                    items = listOf(
                        "(｀・ω・´)", "(・д・)", "(ーー;)", "(#^.^#)", "(￣^￣)", "(¬_¬)",
                        "( ˘•ω•˘ )", "(｀ε´)", "(ಠ_ಠ)", "(눈_눈)", "(ง •̀_•́)ง", "(╯°□°)╯"
                    )
                )
            )
        ),
        TopCategory(
            id = "emoji",
            label = "絵文字",
            subCategories = listOf(
                SubCategory(
                    id = "faces",
                    label = "顔・感情",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂",
                        "🙂", "🙃", "😉", "😊", "😇", "🥰", "😍", "🤩",
                        "😘", "😗", "😚", "😋", "😛", "😜", "🤪", "😝",
                        "🤗", "🤭", "🤫", "🤔", "🤐", "🤨", "😐", "😑",
                        "😶", "😏", "😒", "🙄", "😬", "😌", "😔", "😪",
                        "😴", "😷", "🤒", "🤕", "🤢", "🤧", "🥵", "🥶",
                        "😵", "🤯", "🥳", "😎", "🤓", "😕", "😟", "😮",
                        "😲", "😳", "🥺", "😢", "😭", "😱", "😖", "😡"
                    )
                ),
                SubCategory(
                    id = "hands",
                    label = "手・人",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "👍", "👎", "👏", "🙌", "👐", "🤲", "🤝", "🙏",
                        "✌️", "🤞", "🤟", "🤘", "👌", "🤌", "🤏", "👈",
                        "👉", "👆", "👇", "☝️", "✋", "🤚", "🖐️", "🖖",
                        "👋", "🤙", "💪", "✍️", "👀", "👁️", "🧠", "🫀",
                        "🙋", "🙆", "🙅", "🙇", "🤦", "🤷", "🧑‍💻", "🏃"
                    )
                ),
                SubCategory(
                    id = "nature",
                    label = "自然・動物",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "🐶", "🐱", "🐭", "🐹", "🐰", "🦊", "🐻", "🐼",
                        "🐯", "🦁", "🐮", "🐷", "🐸", "🐵", "🐔", "🐧",
                        "🐦", "🦆", "🦅", "🦉", "🐝", "🦋", "🐢", "🐬",
                        "🐳", "🦈", "🌸", "🌺", "🌻", "🌹", "🌷", "🍀",
                        "🌿", "🍁", "🍂", "🌲", "🌴", "☀️", "🌤️", "⛅",
                        "🌧️", "⛈️", "❄️", "🌈", "🌙", "⭐", "🌟", "🔥"
                    )
                ),
                SubCategory(
                    id = "food",
                    label = "食べ物・飲み物",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "🍎", "🍊", "🍋", "🍌", "🍉", "🍇", "🍓", "🍑",
                        "🍈", "🍒", "🍅", "🥕", "🌽", "🥦", "🍞", "🥐",
                        "🍙", "🍚", "🍛", "🍜", "🍝", "🍣", "🍤", "🍱",
                        "🍢", "🍡", "🍦", "🍰", "🎂", "🍪", "🍩", "🍫",
                        "☕", "🍵", "🧃", "🥤", "🍺", "🍻", "🥂", "🍷"
                    )
                ),
                SubCategory(
                    id = "places",
                    label = "乗り物・場所",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "🚗", "🚕", "🚌", "🚓", "🚑", "🚲", "🏍️", "🚄",
                        "🚆", "🚇", "✈️", "🚀", "🚢", "🏠", "🏢", "🏫",
                        "🏥", "🏪", "🏨", "🏰", "⛩️", "🗼", "🗾", "🗻",
                        "🏖️", "⛰️", "🏕️", "🏙️", "🌉", "🗽", "🎡", "🏟️"
                    )
                ),
                SubCategory(
                    id = "objects",
                    label = "物・仕事",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "📱", "💻", "🖥️", "⌨️", "🖱️", "📷", "🎥", "🎧",
                        "🎤", "🎵", "🎮", "📺", "⏰", "📅", "📝", "📚",
                        "📖", "📌", "📎", "✂️", "🔑", "🔒", "💡", "🔋",
                        "🔧", "🔨", "⚙️", "📦", "🎁", "🎉", "🎊", "💰"
                    )
                ),
                SubCategory(
                    id = "hearts",
                    label = "記号・ハート",
                    columns = 8,
                    textSizeSp = 21f,
                    items = listOf(
                        "❤️", "🧡", "💛", "💚", "💙", "💜", "🖤", "🤍",
                        "🤎", "💔", "❣️", "💕", "💞", "💓", "💗", "💖",
                        "💘", "💝", "✨", "💫", "💯", "✅", "☑️", "❌",
                        "⭕", "⚠️", "❗", "❓", "💤", "💢", "💥", "🔔"
                    )
                )
            )
        )
    )

    const val USER_KAOMOJI_SUB_ID = "user_kaomoji"

    fun resolveCategories(userKaomoji: List<String>): List<TopCategory> {
        val cleaned = userKaomoji.map { it.trim() }.filter { it.isNotEmpty() }.distinct()
        if (cleaned.isEmpty()) return categories
        return categories.map { cat ->
            if (cat.id != "kaomoji") {
                cat
            } else {
                val userSub = SubCategory(
                    id = USER_KAOMOJI_SUB_ID,
                    label = "ユーザー辞書",
                    columns = 2,
                    textSizeSp = 12f,
                    items = cleaned
                )
                cat.copy(subCategories = listOf(userSub) + cat.subCategories)
            }
        }
    }

    fun resolveTabSelection(cats: List<TopCategory>, topId: String?, subId: String?): Pair<Int, Int> {
        if (cats.isEmpty()) return 0 to 0
        val topIdx = cats.indexOfFirst { it.id == topId }.let { if (it >= 0) it else 0 }
        val subs = cats[topIdx].subCategories
        val subIdx = if (!subId.isNullOrEmpty()) {
            subs.indexOfFirst { it.id == subId }.let { if (it >= 0) it else 0 }
        } else {
            0
        }
        return topIdx to subIdx
    }
}
