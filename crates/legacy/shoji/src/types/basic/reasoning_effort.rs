use std::{
    fmt::{self, Display},
    str::FromStr,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

#[bindings::export(Enumeration)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    Disabled,
    Default,
    Low,
    Medium,
    High,
    XHigh,
}

impl FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "disabled" | "none" => Ok(ReasoningEffort::Disabled),
            "default" => Ok(ReasoningEffort::Default),
            "low" | "minimal" => Ok(ReasoningEffort::Low),
            "medium" => Ok(ReasoningEffort::Medium),
            "high" => Ok(ReasoningEffort::High),
            "xhigh" | "max" | "ultra" => Ok(ReasoningEffort::XHigh),
            other => Err(format!("Unknown reasoning effort: {other}")),
        }
    }
}

impl Display for ReasoningEffort {
    fn fmt(
        &self,
        formatter: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        let name = match self {
            ReasoningEffort::Disabled => "disabled",
            ReasoningEffort::Default => "default",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
        };
        write!(formatter, "{name}")
    }
}

impl Serialize for ReasoningEffort {
    fn serialize<S: Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'d> Deserialize<'d> for ReasoningEffort {
    fn deserialize<D: Deserializer<'d>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        ReasoningEffort::from_str(&name).map_err(de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::ReasoningEffort;
    use std::str::FromStr;

    #[test]
    fn parses_disabled_and_openai_hermes_aliases() {
        assert_eq!(ReasoningEffort::from_str("disabled").unwrap(), ReasoningEffort::Disabled);
        assert_eq!(ReasoningEffort::from_str("none").unwrap(), ReasoningEffort::Disabled);
        assert_eq!(ReasoningEffort::from_str("minimal").unwrap(), ReasoningEffort::Low);
        assert_eq!(ReasoningEffort::from_str("max").unwrap(), ReasoningEffort::XHigh);
        assert_eq!(ReasoningEffort::from_str("ultra").unwrap(), ReasoningEffort::XHigh);
        assert_eq!(ReasoningEffort::Disabled.to_string(), "disabled");
        assert!(ReasoningEffort::from_str("invalid").is_err());
    }
}
